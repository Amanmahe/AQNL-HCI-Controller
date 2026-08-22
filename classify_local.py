"""
classify_local.py
------------------
Connects to your NPG-Lite BLE device(s) exactly like record_gesture.py
and classify_live.py do, applies the same Notch + EMG filtering in real
time, but classifies each window LOCALLY against a downloaded Edge
Impulse model - no upload, no cloud round trip. This is genuine
real-time: single-digit-to-low-double-digit milliseconds per window on a
normal laptop (or the Uno Q's Cortex-A53), versus the 1-3+ second round
trip of classify_live.py.

Prerequisites (see the setup steps you were given alongside this file):
  1. Node.js/npm installed, then: npm install -g edge-impulse-linux --unsafe-perm
  2. pip install edge_impulse_linux
  3. Download your trained model as a native binary for this machine:
       edge-impulse-linux-runner --download modelfile.eim --api-key $EI_CLASS_KEY --clean
     Re-run this any time after train_model_trigger.py retrains the model,
     to refresh modelfile.eim with the latest version.

How it works:
  ImpulseRunner loads modelfile.eim - a native binary containing your
  project's DSP block (Spectral Analysis) AND trained model, compiled
  for your machine's CPU. runner.init() tells us exactly how many raw
  values one window must contain (window_size_ms * sampling_rate *
  num_channels) and in what order - so the window length here is read
  FROM THE MODEL, not guessed or passed on the command line, which
  guarantees it always matches whatever the model was actually trained
  on. Each window's raw filtered channel values (same filtering as
  record_gesture.py, sample-major / channel-interleaved) are handed to
  runner.classify() locally - no upload/delete cleanup, no cloud round trip.

Confidence threshold:
  Each window's classification returns a probability per label. A
  prediction is only reported as "confirmed" if its top score is >=
  --threshold (default 0.95). Anything below that is printed as
  "uncertain" so you can see what the model was leaning toward without
  treating it as a firm gesture detection. This matters most right at
  gesture onset/offset and during rest, where windows are often mixed.

Sending keystrokes to another machine over Wi-Fi (e.g. play a game on your
laptop while inference runs here on the Uno Q):
  Pass --send-to <laptop-ip> and this script will fire a small UDP packet
  each time a gesture's confirmed-state CHANGES (edge-triggered, not once
  per window) - one packet when a gesture becomes confirmed, another when
  it stops being confirmed. Run key_receiver.py on the laptop to turn
  those packets into actual keypresses via pynput. This script itself does
  NOT press any keys and does NOT need pynput - it only sends a tiny JSON
  UDP packet, so it stays lightweight on the Uno Q side. See
  key_receiver.py's own docstring for setup on the laptop side.

Optional accelerometer gating (--accel):
  Pass --accel and, right after you pick your BLE devices (before
  connecting), you'll also be asked (a) which ONE of them to use as the
  accelerometer source, and (b) which movement should drive it - "Up /
  Down" or "Left / Right" (pick whichever one you're actually going to
  use; see AXIS_CHOICES's comment for what that selects under the hood).
  "accelA" and "accelB" are NOT the two physical devices - they're two
  arbitrary poses YOU define on that single chosen device, on top of a
  third built-in "rest" pose.

  Calibration runs automatically the moment streaming starts (right after
  the START command goes out to the devices, before the classify loop
  begins) - no separate step, no saved/reused calibration file, it's
  fresh every run:
    1. "Hold REST"    - stay still in your normal resting position
    2. "Hold accelA"  - move to and hold whatever you want accelA to mean
    3. "Hold accelB"  - move to and hold whatever you want accelB to mean

  From those three holds it picks out just your chosen axis and sets a
  threshold HALFWAY between rest and each pose. At runtime it's a simple
  threshold crossing, nothing fancier: once the live value on that axis
  goes ABOVE the upper threshold, that's reported as whichever of
  accelA/accelB calibrated higher; once it goes BELOW the lower
  threshold, that's the other one; in between reads as rest. Locally, all
  three states print so you can see what's happening. But when --send-to
  is set, ONLY accelA and accelB are ever sent as an active state -
  "rest" is treated as "nothing active" (same as a gesture with no
  confirmed label), so going back to rest just sends the "stop" for
  whichever of accelA/accelB was previously active. This keeps the UDP
  stream to "gesture" events plus "accelA-or-accelB is/isn't currently
  held" - never a stream of "rest" spam.

Usage:
    python classify_local.py --model modelfile.eim
    python classify_local.py --model modelfile.eim --stride_ms 200        # more frequent predictions
    python classify_local.py --model modelfile.eim --threshold 0.95       # explicit confidence threshold
    python classify_local.py --model modelfile.eim --threshold 0.85       # looser threshold

    # send gesture events to a laptop at 192.168.1.42 on the same Wi-Fi,
    # for key_receiver.py to turn into keystrokes there
    python classify_local.py --model modelfile.eim --send-to 192.168.1.42

    # also calibrate + classify accelA/accelB and include them in the stream
    python classify_local.py --model modelfile.eim --send-to 192.168.1.42 --accel

Must be run from the same folder as record_gesture.py (reuses its BLE
connection, filter, and channel-ordering code directly).
"""

import argparse
import asyncio
import json
import os
import signal
import socket
import sys
import threading
import time

from edge_impulse_linux.runner import ImpulseRunner

from record_gesture import (
    DeviceRecorder,
    SAMPLING_RATE,
    channel_position_sort_key,
    discover_devices,
    select_devices,
    _warn_unknown_positions,
)

# ==============================
# Accelerometer calibration (--accel)
# ==============================
# See the module docstring's "Optional accelerometer gating" section for
# the full picture. Kept as plain functions (not a class) since all the
# state that matters - the calibrated threshold(s) - is just a small dict
# passed around, and there's only ever one accel device per session.
#
# How classification works (deliberately simple): pick ONE axis (up/down
# or left/right - see AXIS_CHOICES), calibrate REST plus two poses
# labeled accelA/accelB, and derive a threshold between rest and each
# pose's value on that axis. At runtime it's just "which side of which
# threshold is the live value on" - no distance math, no 3-axis
# comparison. Whichever of accelA/accelB calibrated to the HIGHER value
# on the chosen axis becomes the "goes above" state; the other becomes
# the "goes below" state.
ACCEL_PHASES = ["rest", "accelA", "accelB"]

ACCEL_PHASE_PROMPTS = {
    "rest": "Hold the device still in your normal REST position.",
    "accelA": "Move to and hold whatever pose you want to label ACCEL A.",
    "accelB": "Move to and hold whatever pose you want to label ACCEL B.",
}

ACCEL_MOVE_SECONDS = 2.5    # time given to get into position before recording starts
ACCEL_HOLD_SECONDS = 3.0    # how long raw accel is actually recorded/averaged per phase
ACCEL_SETTLE_SECONDS = 0.5  # samples in this initial slice of the hold window are dropped
                             # (still finishing the move into position, not a clean hold)

# Which raw accel component (index into an (ax, ay, az) triple) each
# friendly axis choice reads. This is a starting guess, not a guarantee -
# the IMU's physical mounting on the board determines which raw axis
# actually corresponds to "up/down" vs "left/right" motion on YOUR wrist,
# and this script has no way to know that. If a choice feels backwards or
# unresponsive once you're watching live values, just pick the other one
# - nothing else about calibration changes.
AXIS_CHOICES = {
    "updown": {"label": "Up / Down", "index": 1},      # ay
    "leftright": {"label": "Left / Right", "index": 0},  # ax
}


def choose_accel_device(recorders):
    """Ask which of the about-to-be-connected devices should be used as
    the accelerometer source. Called BEFORE connecting (right after device
    roles/positions are picked), so only role/position/name are shown -
    nothing here needs a live BLE connection yet."""
    print("\nWhich device should be used for the accelerometer (--accel)?")
    for i, r in enumerate(recorders):
        print(f"  [{i}] {r.role} [{r.name}] position={r.position}")
    while True:
        ans = input("  Choose a number: ").strip()
        try:
            idx = int(ans)
            if 0 <= idx < len(recorders):
                return recorders[idx]
        except ValueError:
            pass
        print("  Invalid choice, try again.")


def choose_axis():
    """Ask which movement should drive accelA/accelB. Just a label picker
    - see AXIS_CHOICES's comment for what it actually selects."""
    keys = list(AXIS_CHOICES.keys())
    print("\nWhich movement should trigger accelA/accelB?")
    for i, k in enumerate(keys):
        print(f"  [{i}] {AXIS_CHOICES[k]['label']}")
    while True:
        ans = input("  Choose a number: ").strip()
        try:
            idx = int(ans)
            if 0 <= idx < len(keys):
                return keys[idx]
        except ValueError:
            pass
        print("  Invalid choice, try again.")


def _accel_mean_vec(samples):
    n = len(samples)
    sx = sum(s[2] for s in samples) / n
    sy = sum(s[3] for s in samples) / n
    sz = sum(s[4] for s in samples) / n
    return (sx, sy, sz)


async def _record_accel_phase(recorder, phase):
    print(f"\n  [{phase}] {ACCEL_PHASE_PROMPTS[phase]}")
    print(f"  Get in position... recording starts in {ACCEL_MOVE_SECONDS:.0f}s.")
    await asyncio.sleep(ACCEL_MOVE_SECONDS)

    start_len = len(recorder.accel_rows)
    print(f"  Recording {phase} now - hold still for {ACCEL_HOLD_SECONDS:.0f}s...")
    t0 = time.time()
    while time.time() - t0 < ACCEL_HOLD_SECONDS:
        await asyncio.sleep(0.05)

    samples = recorder.accel_rows[start_len:]
    if not samples:
        raise RuntimeError(
            f"No accel samples were captured during the '{phase}' phase - make sure "
            f"streaming actually started (the firmware only emits IMU data while its "
            f"main data-characteristic streaming is running)."
        )

    # Drop the first ACCEL_SETTLE_SECONDS worth of samples - those are
    # still the tail end of moving into position, not a clean hold.
    settle_cut = None
    for i, s in enumerate(samples):
        if s[0] - samples[0][0] >= ACCEL_SETTLE_SECONDS:
            settle_cut = i
            break
    clean_samples = samples[settle_cut:] if settle_cut is not None else samples

    vec = _accel_mean_vec(clean_samples)
    print(f"  [{phase}] captured {len(clean_samples)} samples, "
          f"mean=({vec[0]:.0f}, {vec[1]:.0f}, {vec[2]:.0f})")
    return vec


def compute_axis_calibration(vectors, axis_key):
    """vectors: {"rest": (ax,ay,az), "accelA": (...), "accelB": (...)}
    (full 3-axis means, as captured by _record_accel_phase). axis_key:
    "updown" or "leftright" (a key in AXIS_CHOICES).

    Picks out just that one axis component from each phase's vector, then
    sets a threshold HALFWAY between rest and each pose - whichever of
    accelA/accelB read HIGHER on that axis becomes upper_label (reported
    once the live value goes ABOVE upper_threshold), the other becomes
    lower_label (reported once the live value goes BELOW
    lower_threshold). Anything in between reads as rest."""
    axis_idx = AXIS_CHOICES[axis_key]["index"]
    rest_v = vectors["rest"][axis_idx]
    a_v = vectors["accelA"][axis_idx]
    b_v = vectors["accelB"][axis_idx]

    if a_v >= b_v:
        upper_label, upper_v = "accelA", a_v
        lower_label, lower_v = "accelB", b_v
    else:
        upper_label, upper_v = "accelB", b_v
        lower_label, lower_v = "accelA", a_v

    return {
        "axis_key": axis_key,
        "axis_index": axis_idx,
        "vectors": vectors,
        "rest_value": rest_v,
        "upper_label": upper_label,
        "upper_threshold": (rest_v + upper_v) / 2.0,
        "lower_label": lower_label,
        "lower_threshold": (rest_v + lower_v) / 2.0,
    }


async def run_accel_calibration(recorder, axis_key):
    """Runs the rest -> accelA -> accelB guided sequence on the chosen
    axis and returns a calibration dict (see compute_axis_calibration()).
    Called right after streaming starts; `recorder` must already have
    start_accel_streaming() running."""
    print(
        f"\n=== Accelerometer calibration ({AXIS_CHOICES[axis_key]['label']}) ===\n"
        "Three short holds: REST, then two poses of your choosing labeled "
        "ACCEL A and ACCEL B. Stay as still as possible during each "
        "'recording' window.\n"
    )
    vectors = {}
    for phase in ACCEL_PHASES:
        vectors[phase] = await _record_accel_phase(recorder, phase)

    calibration = compute_axis_calibration(vectors, axis_key)
    print(
        f"\nCalibration complete. {calibration['upper_label']} fires above "
        f"{calibration['upper_threshold']:.0f}, {calibration['lower_label']} fires below "
        f"{calibration['lower_threshold']:.0f} (rest was {calibration['rest_value']:.0f}).\n"
    )
    return calibration


def classify_accel_state(sample, calibration):
    """sample: (ax, ay, az) raw accel. Reads just the one calibrated axis
    and returns whichever of upper_label/lower_label the live value has
    crossed into, or 'rest' if it's between the two thresholds."""
    value = sample[calibration["axis_index"]]
    if value >= calibration["upper_threshold"]:
        return calibration["upper_label"]
    if value <= calibration["lower_threshold"]:
        return calibration["lower_label"]
    return "rest"


def _accel_send_label(accel_state):
    """Only accelA/accelB ever count as an "active" accel state for the
    UDP stream - rest maps to None (i.e. "nothing active"), same meaning
    as a gesture with no confirmed label. See the module docstring's
    accelerometer section for why."""
    return accel_state if accel_state in ("accelA", "accelB") else None


class GestureSender:
    """Fires small JSON UDP packets to a receiver (key_receiver.py, usually
    running on your laptop) whenever the CONFIRMED gesture changes - not
    once per window. Without this edge-triggering, holding a gesture for
    2 seconds at a 200ms stride would fire ~10 "start" events instead of
    one start + one stop, which would spam the receiver and make "hold"
    mode impossible to implement sanely on the receiving end.

    Wire format (UDP, one JSON object per packet, no framing needed since
    each packet is one datagram): {"type": "gesture", "label": "fist",
    "event": "start"} or {"type": "gesture", "label": "fist", "event":
    "stop"}. UDP is used instead of TCP deliberately - for a real-time
    control signal like this, a dropped packet (rare on a local Wi-Fi
    network) is far less disruptive than the added latency/retransmit
    stalls TCP can introduce; a missed "stop" is the main risk, which is
    why the receiver also supports a --release-after-ms safety timeout
    (see key_receiver.py).

    When --accel is enabled, this same sender ALSO carries the
    accelerometer state, as a second, INDEPENDENT edge-triggered stream
    tagged "type": "accel" instead of "gesture" - e.g. {"type": "accel",
    "label": "accelA", "event": "start"}. It has its own active-state
    tracking (active_accel_label), completely separate from the gesture
    one, since a gesture and an accel pose can be active at the same time
    and change independently. Only "accelA"/"accelB" are ever sent as an
    active label - "rest" never is (see _accel_send_label() above)."""

    def __init__(self, host, port):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.active_label = None
        self.active_accel_label = None

    def _send(self, msg_type, label, event):
        try:
            payload = json.dumps({"type": msg_type, "label": label, "event": event}).encode("utf-8")
            self.sock.sendto(payload, self.addr)
        except OSError as e:
            print(f"  (warning) failed to send '{event}' for '{msg_type}:{label}' to {self.addr}: {e}")

    def update(self, confirmed_label):
        """Call once per window with the current confirmed GESTURE label
        (or None if nothing's confirmed this window). Sends stop/start
        packets only on an actual change."""
        if confirmed_label == self.active_label:
            return
        if self.active_label is not None:
            self._send("gesture", self.active_label, "stop")
        if confirmed_label is not None:
            self._send("gesture", confirmed_label, "start")
        self.active_label = confirmed_label

    def update_accel(self, accel_label):
        """Same idea as update(), but for the accelerometer state. Pass
        the result of _accel_send_label() here, not the raw
        classify_accel_state() output - "rest" must already have been
        converted to None before it reaches this method."""
        if accel_label == self.active_accel_label:
            return
        if self.active_accel_label is not None:
            self._send("accel", self.active_accel_label, "stop")
        if accel_label is not None:
            self._send("accel", accel_label, "start")
        self.active_accel_label = accel_label

    def release_all(self):
        """Call on shutdown so a held key doesn't get stuck down on the
        receiver if this script exits mid-gesture/mid-accel-state."""
        if self.active_label is not None:
            self._send("gesture", self.active_label, "stop")
            self.active_label = None
        if self.active_accel_label is not None:
            self._send("accel", self.active_accel_label, "stop")
            self.active_accel_label = None
        self.sock.close()


async def local_classify_loop(recorders, runner, model_info, stride_ms, threshold, sender=None,
                               accel_recorder=None, accel_calibration=None, stop_event=None):
    recorders_sorted = sorted(recorders, key=channel_position_sort_key)
    _warn_unknown_positions(recorders_sorted)
    num_channels = sum(r.channels for r in recorders_sorted)

    params = model_info["model_parameters"]
    input_features_count = params["input_features_count"]
    labels = params["labels"]
    window_samples = input_features_count // num_channels
    if window_samples * num_channels != input_features_count:
        print(
            f"  (warning) model expects {input_features_count} raw values but that "
            f"doesn't divide evenly by {num_channels} channels - check your connected "
            f"devices match the channels this model was trained on."
        )
    window_ms = window_samples / SAMPLING_RATE * 1000
    stride_samples = int(round(stride_ms / 1000 * SAMPLING_RATE))

    print(
        f"\nModel expects {num_channels} channels, {window_samples} samples/window "
        f"(~{window_ms:.0f}ms @ {SAMPLING_RATE}Hz), labels={labels}. "
        f"Classifying every {stride_ms}ms, locally, no network. "
        f"Confidence threshold={threshold:.2f}. Press Enter or Ctrl+C to stop.\n"
    )

    loop = asyncio.get_event_loop()
    # If main() already made a stop_event (so it can also wire Ctrl+C into
    # it via a SIGINT handler - see main()), reuse that one; otherwise make
    # our own, so this function still works standalone.
    if stop_event is None:
        stop_event = asyncio.Event()

    # Enter-to-stop runs on a DAEMON thread, not loop.run_in_executor()'s
    # default executor. input() can't be cancelled once it's blocked on
    # stdin - with a non-daemon thread (what run_in_executor used to use),
    # that thread would sit there forever and Python refuses to fully exit
    # until every non-daemon thread finishes, which is what caused the
    # "have to hit Ctrl+C three times" hang. A daemon thread gets silently
    # dropped at process exit instead - harmless here since all it does is
    # set a flag we no longer need by then.
    def _watch_input():
        try:
            input()
        except (EOFError, OSError):
            pass
        loop.call_soon_threadsafe(stop_event.set)

    threading.Thread(target=_watch_input, daemon=True).start()

    next_window_start = 0
    window_num = 0
    last_accel_state = None
    while not stop_event.is_set():
        # Accelerometer state is checked every loop tick, independent of
        # the EMG window/stride cadence below - accel_rows fills
        # continuously once accel_recorder.start_accel_streaming() is
        # running, so there's no reason to wait for an EMG window boundary
        # before noticing a pose change. Edge-triggered locally (only
        # prints on an actual state change); the UDP send below is
        # separately edge-triggered inside GestureSender.update_accel().
        if accel_recorder is not None and accel_calibration is not None and accel_recorder.accel_rows:
            ax, ay, az = accel_recorder.accel_rows[-1][2:5]
            accel_state = classify_accel_state((ax, ay, az), accel_calibration)
            if accel_state != last_accel_state:
                print(f"  [accel] -> {accel_state}   (ax={ax}, ay={ay}, az={az})")
                last_accel_state = accel_state
            if sender is not None:
                # rest/uncertain -> None: never sent as an "active" accel state.
                sender.update_accel(_accel_send_label(accel_state))

        avail = min(len(r.rows) for r in recorders_sorted)
        window_end = next_window_start + window_samples
        if avail < window_end:
            await asyncio.sleep(0.01)
            continue

        window_num += 1
        features = []
        for i in range(next_window_start, window_end):
            for r in recorders_sorted:
                features.extend(r.rows[i][2:])  # that device's filtered channel values

        t0 = time.time()
        res = runner.classify(features)
        latency_ms = (time.time() - t0) * 1000

        result = res.get("result", {})
        scores = result.get("classification")
        confirmed_label = None
        if scores:
            best_label, best_score = max(scores.items(), key=lambda kv: kv[1])
            others = ", ".join(f"{k}={v:.2f}" for k, v in
                                sorted(scores.items(), key=lambda kv: -kv[1]) if k != best_label)
            if best_score >= threshold:
                confirmed_label = best_label
                print(f"  window #{window_num} [{latency_ms:.1f}ms] -> {best_label} ({best_score:.2f})   ({others})")
            else:
                print(
                    f"  window #{window_num} [{latency_ms:.1f}ms] -> uncertain, "
                    f"best={best_label} ({best_score:.2f} < {threshold:.2f})   ({others})"
                )
        elif "anomaly" in result:
            print(f"  window #{window_num} [{latency_ms:.1f}ms] -> anomaly score {result['anomaly']:.3f}")
        else:
            print(f"  window #{window_num} [{latency_ms:.1f}ms] -> {result}")

        if sender is not None:
            sender.update(confirmed_label)

        next_window_start += stride_samples

    # No thread cleanup needed here - _watch_input's thread is a daemon
    # (see above); if it's still blocked on input() (e.g. we're exiting
    # because of Ctrl+C, not Enter), it'll just be dropped at process
    # exit instead of blocking it.


async def main():
    ap = argparse.ArgumentParser(description="Real-time LOCAL classification (no network) against a downloaded model.")
    ap.add_argument("--model", type=str, required=True,
                     help="Path to the .eim model file downloaded via edge-impulse-linux-runner --download.")
    ap.add_argument("--stride_ms", type=int, default=200,
                     help="How often to classify a new window, in ms (default 200 - this can be "
                          "much more frequent than the cloud version since there's no round trip).")
    ap.add_argument("--threshold", type=float, default=0.99,
                     help="Minimum confidence (0-1) for a prediction to be reported as confirmed "
                          "rather than 'uncertain' (default 0.99).")
    ap.add_argument("--send-to", dest="send_to", type=str, default=None,
                     help="IP address of the laptop running key_receiver.py, e.g. 192.168.1.42 "
                          "(must be on the same Wi-Fi/LAN). If omitted, this script only prints "
                          "predictions locally and sends nothing over the network.")
    ap.add_argument("--send-port", dest="send_port", type=int, default=5115,
                     help="UDP port key_receiver.py is listening on (default 5115, must match "
                          "the receiver's --port).")
    ap.add_argument("--accel", action="store_true",
                     help="Also use the accelerometer on one of your connected devices (you'll "
                          "be asked which, right after picking devices). Calibrates rest/accelA/"
                          "accelB automatically the moment streaming starts, then classifies and "
                          "(with --send-to) sends whichever of accelA/accelB is currently "
                          "detected - rest is never sent, only logged locally.")
    args = ap.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        print(f"Error: --threshold must be between 0 and 1 (got {args.threshold}).")
        sys.exit(1)

    # ImpulseRunner launches this as a subprocess internally. A bare relative
    # filename (no "/" in it) gets resolved by Python's subprocess launcher
    # via a PATH search, not "current directory" - so it fails with ENOENT
    # ("No such file or directory") even when the file is sitting right
    # there, unless it's given as an absolute path (or prefixed with "./").
    # Resolving to an absolute path here sidesteps that entirely.
    model_path = os.path.abspath(args.model)
    if not os.path.isfile(model_path):
        print(f"Error: model file not found at '{model_path}'.")
        sys.exit(1)

    runner = ImpulseRunner(model_path)
    try:
        model_info = runner.init()
    except Exception as e:
        print(f"Error loading model file '{model_path}': {e}")
        print("Make sure you've downloaded it with: edge-impulse-linux-runner --download modelfile.eim --api-key $EI_CLASS_KEY")
        sys.exit(1)
    print(f"Loaded model: {model_info['project']['name']} (owner: {model_info['project']['owner']})")

    sender = None
    if args.send_to:
        sender = GestureSender(args.send_to, args.send_port)
        print(f"Sending gesture events to {args.send_to}:{args.send_port} "
              f"(run key_receiver.py there to turn them into keystrokes).")

    found = await discover_devices()
    print("\nFound devices:")
    for i, d in enumerate(found):
        print(f"  [{i}] {d.name} - {d.address}")
    devices = select_devices(found)

    recorders = [
        DeviceRecorder(dev, out_path=None, channels=channels, role=role, position=position)
        for dev, role, channels, position in devices
    ]

    # Ask which device is the accel source, and which movement drives it,
    # right here at connection time - before actually connecting - since
    # neither answer needs a live BLE connection.
    accel_recorder = choose_accel_device(recorders) if args.accel else None
    accel_axis_key = choose_axis() if args.accel else None

    print(f"\nConnecting to {len(recorders)} device(s)...")
    for r in recorders:
        print(f"  Connecting to {r.role} [{r.name}] position={r.position} ({r.ble_device.address}, {r.channels}ch)...")
        await r.connect()
    print("  All devices connected.")
    await asyncio.gather(*(r.start_streaming() for r in recorders))

    # Calibration happens the moment streaming starts, before the classify
    # loop begins - fresh every run, no saved/reused calibration file.
    accel_calibration = None
    if accel_recorder is not None:
        await accel_recorder.start_accel_streaming()
        accel_calibration = await run_accel_calibration(accel_recorder, accel_axis_key)

    # Wire Ctrl+C into the SAME stop_event the "press Enter" watcher inside
    # local_classify_loop uses, instead of letting KeyboardInterrupt
    # propagate and cancel the running task. Cancellation mid-await was
    # what caused the disconnect cleanup below to race/hang on Ctrl+C -
    # this way Ctrl+C just stops the loop normally, same as pressing
    # Enter, and the try/finally disconnect below runs uninterrupted.
    stop_event = asyncio.Event()
    loop = asyncio.get_event_loop()
    try:
        loop.add_signal_handler(signal.SIGINT, stop_event.set)
    except NotImplementedError:
        pass  # e.g. Windows - Ctrl+C falls back to the default KeyboardInterrupt handling instead

    try:
        await local_classify_loop(
            recorders, runner, model_info, args.stride_ms, args.threshold, sender=sender,
            accel_recorder=accel_recorder, accel_calibration=accel_calibration,
            stop_event=stop_event,
        )
    finally:
        print("\nStopping and disconnecting...")
        if sender is not None:
            sender.release_all()  # don't leave a key stuck down on the receiver
        await asyncio.gather(*(r.stop_and_disconnect() for r in recorders))
        runner.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
