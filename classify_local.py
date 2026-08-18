"""
classify_local.py
------------------
Connects to your NPG-Lite BLE device(s) exactly like record_gesture.py
and classify_live.py do, applies the same Notch + EMG filtering in real
time, but classifies each window LOCALLY against a downloaded Edge
Impulse model - no upload, no cloud round trip. This is genuine
real-time: single-digit-to-low-double-digit milliseconds per window on a
normal laptop, versus the 1-3+ second round trip of classify_live.py.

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
  runner.classify() and the result printed immediately - no network
  call, no polling, no upload/delete cleanup.

Confidence threshold:
  Each window's classification returns a probability per label. A
  prediction is only reported as "confirmed" if its top score is >=
  --threshold (default 0.95). Anything below that is printed as
  "uncertain" so you can see what the model was leaning toward without
  treating it as a firm gesture detection. This matters most right at
  gesture onset/offset and during rest, where windows are often mixed.

Usage:
    python classify_local.py --model modelfile.eim
    python classify_local.py --model modelfile.eim --stride_ms 200        # more frequent predictions
    python classify_local.py --model modelfile.eim --threshold 0.95       # explicit confidence threshold
    python classify_local.py --model modelfile.eim --threshold 0.85       # looser threshold

Must be run from the same folder as record_gesture.py (reuses its BLE
connection, filter, and channel-ordering code directly).
"""

import argparse
import asyncio
import os
import sys
import time

from edge_impulse_linux.runner import ImpulseRunner

from record_gesture_slctdevice_edgeimpulse import (
    DeviceRecorder,
    SAMPLING_RATE,
    channel_position_sort_key,
    discover_devices,
    select_devices,
    _warn_unknown_positions,
)


async def local_classify_loop(recorders, runner, model_info, stride_ms, threshold):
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
        f"Confidence threshold={threshold:.2f}. Press Enter to stop.\n"
    )

    loop = asyncio.get_event_loop()
    stop_event = asyncio.Event()

    async def watch_input():
        await loop.run_in_executor(None, input)
        stop_event.set()

    input_task = asyncio.ensure_future(watch_input())

    next_window_start = 0
    window_num = 0
    while not stop_event.is_set():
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
        if scores:
            best_label, best_score = max(scores.items(), key=lambda kv: kv[1])
            others = ", ".join(f"{k}={v:.2f}" for k, v in
                                sorted(scores.items(), key=lambda kv: -kv[1]) if k != best_label)
            if best_score >= threshold:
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

        next_window_start += stride_samples

    input_task.cancel()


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
    await asyncio.gather(*(r.start_streaming() for r in recorders))

    try:
        await local_classify_loop(recorders, runner, model_info, args.stride_ms, args.threshold)
    finally:
        print("\nStopping and disconnecting...")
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