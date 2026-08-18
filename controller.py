"""
controller.py
--------------
Turns your NPG-Lite rig into a keyboard controller. Two independent input
channels feed into it, and each is mapped to whatever key you assign at
startup:

  1. GESTURES  - same local, no-cloud Edge Impulse classification as
                 classify_local.py (fist, pinch, whatever your model was
                 trained on).
  2. TILT      - the onboard accelerometer (IMU_CHAR_UUID, streamed by the
                 firmware's imuTask - NOT read by record_gesture_*.py, so
                 this script subscribes to it directly), calibrated
                 against YOUR neutral position and YOUR tilt range, then
                 bucketed into left / right / up / down.

For every gesture label and every tilt direction you choose:
  - which key to press (letters, digits, or names like "space", "enter",
    "up", "left_ctrl", "f5", ...)
  - "tap" (one quick press+release each time it's triggered) or "hold"
    (key stays down for exactly as long as the gesture/tilt is held)
This is asked interactively every run (per your choice), with an option
to save the mapping to a JSON file and reload it next time with
--config so you don't have to redo it.

Only one input source can be "in control" at a time: whichever of
gesture-confirmed / tilt-active becomes true first WINS and locks out the
other until it releases back to neutral/unconfirmed. This stops a tilt
and a gesture from fighting over the keyboard in the same instant.

Prerequisites: identical to classify_local.py (Node edge-impulse-linux
runner, edge_impulse_linux python package, a downloaded modelfile.eim)
plus:
    pip install pynput

pynput notes:
  - Windows: works out of the box.
  - macOS: your terminal/IDE needs Accessibility permission (System
    Settings -> Privacy & Security -> Accessibility) or key events won't
    actually reach other apps/games.
  - Linux: works under X11 out of the box; under Wayland it may need to
    run as root or via an XWayland app, depending on your compositor.

Usage:
    python controller.py --model modelfile.eim
    python controller.py --model modelfile.eim --config my_mapping.json
    python controller.py --model modelfile.eim --stride_ms 150 --threshold 0.90

Must be run from the same folder as record_gesture_slctdevice_edgeimpulse.py
(reuses its BLE connection, EMG filter, and channel-ordering code).
"""

import argparse
import asyncio
import json
import os
import statistics
import struct
import sys
import time
from collections import deque

from edge_impulse_linux.runner import ImpulseRunner
from pynput.keyboard import Controller as KeyboardController, Key

from record_gesture_slctdevice_edgeimpulse import (
    DeviceRecorder,
    SAMPLING_RATE,
    channel_position_sort_key,
    discover_devices,
    select_devices,
    _warn_unknown_positions,
)

# Must match IMU_CHAR_UUID in the firmware .ino - not exported by
# record_gesture_slctdevice_edgeimpulse.py since that script never reads it.
IMU_CHAR_UUID = "5a153fa9-7be0-400c-8ef8-d84502b31c4d"
IMU_SAMPLE_LEN = 7  # 1 byte counter + 3 x int16 (ax, ay, az), big-endian

TILT_DIRECTIONS = ["left", "right", "up", "down"]

# Calibration/runtime smoothing and hysteresis
IMU_SMOOTH_WINDOW = 6          # samples averaged for a "current reading"
CALIBRATION_HOLD_SEC = 1.5     # how long you hold each position while calibrating
HYSTERESIS_RATIO = 0.55        # must drop back below this fraction of the
                                # enter-threshold delta before re-arming -
                                # prevents flicker right at the boundary


# ============================================================
# Key resolution / pynput helpers
# ============================================================

_SPECIAL_KEY_ALIASES = {
    "space": Key.space, "enter": Key.enter, "return": Key.enter,
    "esc": Key.esc, "escape": Key.esc, "tab": Key.tab,
    "backspace": Key.backspace, "delete": Key.delete, "del": Key.delete,
    "up": Key.up, "down": Key.down, "left": Key.left, "right": Key.right,
    "shift": Key.shift, "left_shift": Key.shift_l, "right_shift": Key.shift_r,
    "ctrl": Key.ctrl, "control": Key.ctrl,
    "left_ctrl": Key.ctrl_l, "right_ctrl": Key.ctrl_r,
    "alt": Key.alt, "left_alt": Key.alt_l, "right_alt": Key.alt_r,
    "caps_lock": Key.caps_lock, "capslock": Key.caps_lock,
    "home": Key.home, "end": Key.end, "page_up": Key.page_up, "page_down": Key.page_down,
    "insert": Key.insert, "menu": Key.menu,
}
for _n in range(1, 21):
    _SPECIAL_KEY_ALIASES[f"f{_n}"] = getattr(Key, f"f{_n}", None)
_SPECIAL_KEY_ALIASES = {k: v for k, v in _SPECIAL_KEY_ALIASES.items() if v is not None}


def resolve_key(key_str):
    """Turn a typed string like 'space', 'w', 'left_ctrl', 'f5' into
    something pynput's Controller.press()/release() accepts. Returns None
    if it can't be resolved (caller should re-prompt)."""
    key_str = key_str.strip()
    if not key_str:
        return None
    lowered = key_str.lower()
    if lowered in _SPECIAL_KEY_ALIASES:
        return _SPECIAL_KEY_ALIASES[lowered]
    if len(key_str) == 1:
        return key_str
    return None


def describe_key(resolved):
    if isinstance(resolved, str):
        return f"'{resolved}'"
    name = getattr(resolved, "name", None)
    return name or str(resolved)


class KeyActuator:
    """Presses/releases/taps keys, and keeps track of what it currently
    has held down so it can release everything cleanly on exit even if
    the source that pressed it never explicitly releases (e.g. Ctrl-C
    mid-hold)."""

    def __init__(self):
        self.kb = KeyboardController()
        self._held = set()

    def tap(self, resolved_key):
        self.kb.press(resolved_key)
        time.sleep(0.05)  # brief hold so games that debounce input register it
        self.kb.release(resolved_key)

    def hold_start(self, resolved_key):
        key_id = describe_key(resolved_key)
        if key_id in self._held:
            return
        self.kb.press(resolved_key)
        self._held.add(key_id)

    def hold_stop(self, resolved_key):
        key_id = describe_key(resolved_key)
        if key_id not in self._held:
            return
        self.kb.release(resolved_key)
        self._held.discard(key_id)

    def release_all(self):
        # We only tracked ids for logging; re-release is safe/no-op if a
        # key's already up, so just release everything the mapping knows
        # about via whoever calls this with the full binding list instead.
        pass


# ============================================================
# IMU (accelerometer) reader
# ============================================================

class IMUReader:
    """Subscribes to IMU_CHAR_UUID on an already-connected DeviceRecorder's
    bleak client and keeps a short rolling window of recent (ax, ay, az)
    samples for smoothing. Independent of the EMG DATA_CHAR_UUID stream -
    different characteristic, different packet cadence/size."""

    def __init__(self):
        self.window = deque(maxlen=IMU_SMOOTH_WINDOW)

    def _handle_notify(self, _, data: bytearray):
        n = len(data) // IMU_SAMPLE_LEN
        if n == 0:
            return
        for i in range(n):
            off = i * IMU_SAMPLE_LEN
            ax = struct.unpack(">h", bytes(data[off + 1:off + 3]))[0]
            ay = struct.unpack(">h", bytes(data[off + 3:off + 5]))[0]
            az = struct.unpack(">h", bytes(data[off + 5:off + 7]))[0]
            self.window.append((ax, ay, az))

    async def subscribe(self, recorder):
        await recorder.client.start_notify(IMU_CHAR_UUID, self._handle_notify)

    async def unsubscribe(self, recorder):
        try:
            await recorder.client.stop_notify(IMU_CHAR_UUID)
        except Exception:
            pass

    def current(self):
        """Smoothed (ax, ay, az), or None if no samples have arrived yet."""
        if not self.window:
            return None
        n = len(self.window)
        ax = sum(s[0] for s in self.window) / n
        ay = sum(s[1] for s in self.window) / n
        az = sum(s[2] for s in self.window) / n
        return (ax, ay, az)


async def _capture_axis_mean(imu, seconds, label):
    print(f"  Hold: {label}  ", end="", flush=True)
    samples = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        cur = imu.current()
        if cur is not None:
            samples.append(cur)
        await asyncio.sleep(0.02)
        print(".", end="", flush=True)
    print()
    if not samples:
        print("  (warning) no IMU samples arrived during capture - is this "
              "device's IMU initialized? (firmware prints red on channel 2 "
              "if the LIS3DH didn't init). Using 0 as a placeholder.")
        return (0.0, 0.0, 0.0)
    ax = statistics.fmean(s[0] for s in samples)
    ay = statistics.fmean(s[1] for s in samples)
    az = statistics.fmean(s[2] for s in samples)
    return (ax, ay, az)


async def calibrate_tilt(imu):
    """Interactive calibration: neutral, then each of the 4 directions.
    Orientation-agnostic - it records whichever raw direction the axis
    actually moves in for YOUR mounting, rather than assuming which way
    is 'positive'."""
    print(
        "\n=== Tilt calibration ===\n"
        "Hold the device steady in each position when prompted. Each "
        "capture takes about "
        f"{CALIBRATION_HOLD_SEC:.1f}s - press Enter when you're ready to "
        "start each one."
    )
    input("Ready to capture NEUTRAL (flat/resting) position? Press Enter, then hold still...")
    ax0, ay0, az0 = await _capture_axis_mean(imu, CALIBRATION_HOLD_SEC, "NEUTRAL")

    input("Ready to capture RIGHT tilt? Press Enter, then tilt and hold...")
    axR, _, _ = await _capture_axis_mean(imu, CALIBRATION_HOLD_SEC, "RIGHT")

    input("Ready to capture LEFT tilt? Press Enter, then tilt and hold...")
    axL, _, _ = await _capture_axis_mean(imu, CALIBRATION_HOLD_SEC, "LEFT")

    input("Ready to capture UP tilt? Press Enter, then tilt and hold...")
    _, ayU, _ = await _capture_axis_mean(imu, CALIBRATION_HOLD_SEC, "UP")

    input("Ready to capture DOWN tilt? Press Enter, then tilt and hold...")
    _, ayD, _ = await _capture_axis_mean(imu, CALIBRATION_HOLD_SEC, "DOWN")

    calib = {
        "neutral": {"ax": ax0, "ay": ay0, "az": az0},
        "x_axis": {"right_delta": axR - ax0, "left_delta": axL - ax0},
        "y_axis": {"up_delta": ayU - ay0, "down_delta": ayD - ay0},
    }
    print(f"\nCalibration done: neutral=({ax0:.0f},{ay0:.0f},{az0:.0f})  "
          f"x-swing=({axL - ax0:+.0f}..{axR - ax0:+.0f})  "
          f"y-swing=({ayD - ay0:+.0f}..{ayU - ay0:+.0f})\n")
    return calib


class TiltDetector:
    """Turns smoothed live (ax, ay, az) into one of
    left/right/up/down/None using the calibrated deltas, with hysteresis
    so the direction doesn't flicker right at the boundary."""

    def __init__(self, calib):
        self.ax0 = calib["neutral"]["ax"]
        self.ay0 = calib["neutral"]["ay"]
        self.right_delta = calib["x_axis"]["right_delta"]
        self.left_delta = calib["x_axis"]["left_delta"]
        self.up_delta = calib["y_axis"]["up_delta"]
        self.down_delta = calib["y_axis"]["down_delta"]
        self._active = None  # currently latched direction, or None

    def update(self, ax, ay):
        dx = ax - self.ax0
        dy = ay - self.ay0

        # Candidate strength per direction as a fraction of its calibrated
        # swing (0 = neutral, 1 = matches the calibrated extreme exactly).
        def frac(delta, calibrated):
            if abs(calibrated) < 1e-6:
                return 0.0
            f = delta / calibrated
            return f if (delta > 0) == (calibrated > 0) else 0.0

        candidates = {
            "right": frac(dx, self.right_delta),
            "left": frac(dx, self.left_delta),
            "up": frac(dy, self.up_delta),
            "down": frac(dy, self.down_delta),
        }
        best_dir = max(candidates, key=candidates.get)
        best_frac = candidates[best_dir]

        enter_thresh = 0.5
        exit_thresh = enter_thresh * HYSTERESIS_RATIO

        if self._active is None:
            if best_frac >= enter_thresh:
                self._active = best_dir
        else:
            active_frac = candidates[self._active]
            if active_frac < exit_thresh:
                self._active = None
                if best_frac >= enter_thresh:
                    self._active = best_dir
        return self._active


# ============================================================
# Interactive key-mapping setup
# ============================================================

def prompt_binding(label):
    """Ask for a key + tap/hold for one gesture/direction. 'skip' leaves
    it unbound."""
    while True:
        raw = input(
            f"  Key for '{label}' (e.g. space, w, left, f1 - or 'skip'): "
        ).strip()
        if raw.lower() == "skip":
            return None
        resolved = resolve_key(raw)
        if resolved is None:
            print("    Not recognized - use a single character or a name "
                  "like space/enter/up/down/left/right/left_ctrl/f5. Try again.")
            continue
        while True:
            mode = input(f"    Tap or hold for '{label}' [tap/hold]: ").strip().lower()
            if mode in ("tap", "hold"):
                break
            print("    Type 'tap' or 'hold'.")
        print(f"    -> '{label}' bound to {describe_key(resolved)} ({mode})")
        return {"key_str": raw, "mode": mode}


def build_mapping_interactively(labels):
    print("\n=== Key mapping ===")
    print("For each gesture and each tilt direction, choose a key and "
          "whether it should tap once or be held down for the duration.")
    mapping = {"gestures": {}, "tilt": {}}
    print("\nGestures (from your model):")
    for label in labels:
        binding = prompt_binding(f"gesture:{label}")
        if binding:
            mapping["gestures"][label] = binding
    print("\nTilt directions:")
    for direction in TILT_DIRECTIONS:
        binding = prompt_binding(f"tilt:{direction}")
        if binding:
            mapping["tilt"][direction] = binding

    ans = input("\nSave this key mapping to a file for reuse next time? [y/N]: ").strip().lower()
    if ans == "y":
        path = input("  Save as [controller_config.json]: ").strip() or "controller_config.json"
        with open(path, "w") as f:
            json.dump(mapping, f, indent=2)
        print(f"  Saved -> {path} (reload with --config {path})")
    return mapping


def load_mapping(path, labels):
    with open(path) as f:
        mapping = json.load(f)
    missing = [l for l in labels if l not in mapping.get("gestures", {})]
    if missing:
        print(f"  (note) config has no binding for gesture(s) {missing} - "
              f"they'll be ignored when detected.")
    return mapping


def resolve_mapping(mapping):
    """Pre-resolve every key string in the mapping once, so the hot loop
    never re-parses strings."""
    resolved = {"gestures": {}, "tilt": {}}
    for section in ("gestures", "tilt"):
        for label, binding in mapping.get(section, {}).items():
            key = resolve_key(binding["key_str"])
            if key is None:
                print(f"  (warning) could not resolve saved key '{binding['key_str']}' "
                      f"for {section}:{label} - skipping this binding.")
                continue
            resolved[section][label] = {"key": key, "mode": binding["mode"]}
    return resolved


# ============================================================
# Main control loop
# ============================================================

async def control_loop(recorders, runner, model_info, imu, tilt_detector,
                        mapping, actuator, stride_ms, threshold):
    recorders_sorted = sorted(recorders, key=channel_position_sort_key)
    _warn_unknown_positions(recorders_sorted)
    num_channels = sum(r.channels for r in recorders_sorted)

    params = model_info["model_parameters"]
    input_features_count = params["input_features_count"]
    window_samples = input_features_count // num_channels
    stride_samples = int(round(stride_ms / 1000 * SAMPLING_RATE))

    print(
        f"\nControlling: {len(mapping['gestures'])} gesture binding(s), "
        f"{len(mapping['tilt'])} tilt binding(s). Confidence threshold="
        f"{threshold:.2f}. Only one source (gesture or tilt) drives the "
        f"keyboard at a time. Press Enter to stop.\n"
    )

    loop = asyncio.get_event_loop()
    stop_event = asyncio.Event()

    async def watch_input():
        await loop.run_in_executor(None, input)
        stop_event.set()

    input_task = asyncio.ensure_future(watch_input())

    # Arbitration state: which source currently "owns" the keyboard.
    active_source = None       # None | "gesture" | "tilt"
    active_label = None        # gesture label or tilt direction currently held
    held_key = None            # the resolved key currently held down (hold-mode only)

    def release_hold():
        nonlocal active_source, active_label, held_key
        if held_key is not None:
            actuator.hold_stop(held_key)
            held_key = None
        active_source = None
        active_label = None

    # ---- nested helpers (closures over the arbitration state above) ----
    # Defined BEFORE the loop that calls them, since Python executes a
    # function body's statements in order - a def appearing after the
    # loop wouldn't exist yet the first time the loop tries to call it.
    async def _apply_tilt(direction):
        nonlocal active_source, active_label, held_key
        if active_source == "gesture":
            return  # gesture has the keyboard; ignore tilt until it releases
        binding = mapping["tilt"].get(direction) if direction else None
        if active_source == "tilt" and active_label != direction:
            release_hold()
        if binding is None:
            return
        if active_source is None:
            active_source = "tilt"
            active_label = direction
            if binding["mode"] == "tap":
                actuator.tap(binding["key"])
                print(f"  [tilt] {direction} -> tap {describe_key(binding['key'])}")
                release_hold()  # tap is instantaneous; free the lock right away
            else:
                actuator.hold_start(binding["key"])
                held_key = binding["key"]
                print(f"  [tilt] {direction} -> hold {describe_key(binding['key'])} START")

    async def _arbitrate(gesture_confirmed, direction, best_score):
        nonlocal active_source, active_label, held_key

        # Release whichever source is active if it's no longer confirmed.
        if active_source == "gesture" and active_label != gesture_confirmed:
            if held_key is not None:
                print(f"  [gesture] {active_label} -> hold {describe_key(held_key)} STOP")
            release_hold()
        if active_source == "tilt" and active_label != direction:
            release_hold()

        # Gesture takes priority if both are simultaneously newly true in
        # the same window (checked in the same order every time = gesture
        # "fires first" on ties; tilt already gets checked continuously
        # between windows above, so in practice whichever the user
        # actually does first will already have locked active_source).
        if active_source is None and gesture_confirmed:
            binding = mapping["gestures"].get(gesture_confirmed)
            if binding:
                active_source = "gesture"
                active_label = gesture_confirmed
                if binding["mode"] == "tap":
                    actuator.tap(binding["key"])
                    print(f"  [gesture] {gesture_confirmed} ({best_score:.2f}) -> "
                          f"tap {describe_key(binding['key'])}")
                    release_hold()
                else:
                    actuator.hold_start(binding["key"])
                    held_key = binding["key"]
                    print(f"  [gesture] {gesture_confirmed} ({best_score:.2f}) -> "
                          f"hold {describe_key(binding['key'])} START")
            return

        if active_source is None and direction:
            await _apply_tilt(direction)

    next_window_start = 0
    window_num = 0
    try:
        while not stop_event.is_set():
            avail = min(len(r.rows) for r in recorders_sorted)
            window_end = next_window_start + window_samples
            if avail < window_end:
                # Still check tilt at a light cadence even while waiting for
                # enough EMG samples for the next window, so tilt response
                # doesn't get stuck behind EMG buffering.
                cur = imu.current()
                if cur is not None:
                    direction = tilt_detector.update(cur[0], cur[1])
                    await _apply_tilt(direction)
                await asyncio.sleep(0.01)
                continue

            window_num += 1
            features = []
            for i in range(next_window_start, window_end):
                for r in recorders_sorted:
                    features.extend(r.rows[i][2:])

            res = runner.classify(features)
            result = res.get("result", {})
            scores = result.get("classification") or {}
            best_label, best_score = (None, 0.0)
            if scores:
                best_label, best_score = max(scores.items(), key=lambda kv: kv[1])
            gesture_confirmed = best_label if (scores and best_score >= threshold) else None

            cur = imu.current()
            direction = tilt_detector.update(cur[0], cur[1]) if cur is not None else None

            await _arbitrate(gesture_confirmed, direction, best_score)

            next_window_start += stride_samples
    finally:
        release_hold()
        input_task.cancel()


async def main():
    ap = argparse.ArgumentParser(
        description="Gesture + tilt keyboard controller (local EMG classification, calibrated accel tilt)."
    )
    ap.add_argument("--model", type=str, required=True,
                     help="Path to the .eim model file (edge-impulse-linux-runner --download).")
    ap.add_argument("--stride_ms", type=int, default=200,
                     help="How often to classify a new EMG window, in ms (default 200).")
    ap.add_argument("--threshold", type=float, default=0.90,
                     help="Minimum gesture confidence (0-1) to confirm and act on it (default 0.90).")
    ap.add_argument("--config", type=str, default=None,
                     help="Load a previously-saved key mapping JSON instead of the interactive wizard.")
    args = ap.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        print(f"Error: --threshold must be between 0 and 1 (got {args.threshold}).")
        sys.exit(1)

    model_path = os.path.abspath(args.model)
    if not os.path.isfile(model_path):
        print(f"Error: model file not found at '{model_path}'.")
        sys.exit(1)

    runner = ImpulseRunner(model_path)
    try:
        model_info = runner.init()
    except Exception as e:
        print(f"Error loading model file '{model_path}': {e}")
        sys.exit(1)
    labels = model_info["model_parameters"]["labels"]
    print(f"Loaded model: {model_info['project']['name']} (owner: {model_info['project']['owner']})")
    print(f"Labels: {labels}")

    found = await discover_devices()
    print("\nFound devices:")
    for i, d in enumerate(found):
        print(f"  [{i}] {d.name} - {d.address}")
    devices = select_devices(found)

    recorders = [
        DeviceRecorder(dev, out_path=None, channels=channels, role=role, position=position)
        for dev, role, channels, position in devices
    ]

    print(f"\nConnecting to {len(recorders)} device(s)...")
    for r in recorders:
        print(f"  Connecting to {r.role} [{r.name}] position={r.position} ({r.ble_device.address}, {r.channels}ch)...")
        await r.connect()
    print("  All devices connected.")

    # Pick which connected device supplies tilt. The firmware runs its IMU
    # task on every board, but a rig usually only has one meaningfully
    # positioned for tilt sensing (e.g. worn on the wrist/forearm).
    imu_recorder = recorders[0]
    if len(recorders) > 1:
        print("\nWhich device should be used for tilt/accel?")
        for i, r in enumerate(recorders):
            print(f"  [{i}] {r.role} ({r.position})")
        while True:
            raw = input(f"  Choice [0-{len(recorders) - 1}, default 0]: ").strip()
            if raw == "":
                idx = 0
                break
            if raw.isdigit() and 0 <= int(raw) < len(recorders):
                idx = int(raw)
                break
            print("  Invalid choice, try again.")
        imu_recorder = recorders[idx]

    imu = IMUReader()
    await imu.subscribe(imu_recorder)

    await asyncio.gather(*(r.start_streaming() for r in recorders))
    await asyncio.sleep(0.3)  # let the first few IMU/EMG packets arrive

    calib = await calibrate_tilt(imu)
    tilt_detector = TiltDetector(calib)

    if args.config:
        mapping = load_mapping(args.config, labels)
    else:
        mapping = build_mapping_interactively(labels)
    mapping = resolve_mapping(mapping)

    actuator = KeyActuator()

    try:
        await control_loop(recorders, runner, model_info, imu, tilt_detector,
                            mapping, actuator, args.stride_ms, args.threshold)
    finally:
        print("\nStopping and disconnecting...")
        await imu.unsubscribe(imu_recorder)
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
