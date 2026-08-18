"""
classify_live.py
-----------------
Connects to your NPG-Lite BLE device(s) (same as record_gesture.py),
applies the same Notch + EMG bandpass filtering in real time, and
classifies each rolling window LIVE against your Edge Impulse project -
printing a predicted gesture + confidence to the terminal as you move,
continuously, until you stop it.

This is genuinely real-time in the sense that it's streaming and
continuous with no "record a file, then classify it" step - but be
aware of what "real-time" means here specifically: each window's
prediction still has to make a round trip to Edge Impulse's cloud
(upload -> look up sample -> classify -> delete), which typically takes
somewhere in the ballpark of 1-3+ seconds depending on your connection
and Edge Impulse's current load. So you'll see a steady stream of
predictions, but each one lags behind the movement that produced it by
that round-trip time - this is NOT sub-100ms control-loop-grade
real-time. If you need that, you'd export the model (Deployment page)
and run it locally with the C++/TFLite SDK instead of this script.

It reuses ALL of its BLE connection, filtering, and channel-ordering
logic directly from record_gesture.py (same folder) rather than
duplicating it - so it stays perfectly consistent with how your
training data was filtered, and any future change to the filters in
record_gesture.py is automatically picked up here too.

How windows are built:
  Each connected device keeps appending filtered samples to its
  DeviceRecorder.rows buffer exactly like during normal recording. This
  script just watches that buffer and, every WINDOW_MS worth of new
  samples (default 1000ms, matching a typical Studio impulse window),
  slices out the most recent window, merges channels in the same
  position-pinned column order record_gesture.py uses, and sends it off
  to be classified.

  Classification calls run as background tasks, and ONLY ONE is ever
  in flight at a time - if a call is still pending when the next window
  is ready, that window is skipped (not queued) so predictions never
  fall further and further behind live data. You'll see a "(skipped,
  still waiting on previous classification)" note when this happens; if
  you see it constantly, increase --window_ms or --stride_ms so windows
  come less often than the round trip takes.

  --stride_ms controls how often a NEW window starts (default: same as
  --window_ms, i.e. non-overlapping windows, matching Edge Impulse's
  default window increase). Set it smaller than --window_ms for
  overlapping windows (more frequent predictions, at the cost of more
  API calls / quota usage).

Usage:
    export EI_CLASS_KEY=ei_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    python classify_live.py --project_id 1086115

    # match a 1000ms window / 500ms stride impulse
    python classify_live.py --project_id 1086115 --window_ms 1000 --stride_ms 500

Requires: bleak, requests  (same as record_gesture.py)
Must be run from the same folder as record_gesture.py and classify_sample.py.
"""

import argparse
import asyncio
import os
import sys
import time

from classify_sample import classify_rows
from record_gesture_slctdevice_edgeimpulse import (
    DeviceRecorder,
    SAMPLING_RATE,
    discover_devices,
    select_devices,
)

# These three helpers are copied here (rather than imported from
# record_gesture.py) so this script doesn't break if your local
# record_gesture.py is an older/different version that doesn't have
# them yet. They mirror record_gesture.py's channel-ordering logic:
# CHANNEL_POSITION_ORDER pins e.g. brachioradialis before
# flexor_carpi_ulnaris regardless of dev1/dev2 selection order, matching
# whatever your training data's column order was.
try:
    from record_gesture_slctdevice_edgeimpulse import CHANNEL_POSITION_ORDER
except ImportError:
    CHANNEL_POSITION_ORDER = []  # unknown positions just sort alphabetically instead


def channel_position_sort_key(r):
    norm = "".join(c for c in r.position if c.isalnum() or c in ("-", "_")).lower()
    try:
        return (0, CHANNEL_POSITION_ORDER.index(norm), "")
    except ValueError:
        return (1, 0, norm)


def channel_headers_for(recorders_sorted):
    headers = []
    for r in recorders_sorted:
        for _ in range(r.channels):
            headers.append(f"ch{len(headers) + 1}_{r.position}")
    return headers


def _warn_unknown_positions(recorders_sorted):
    unknown_positions = sorted({
        r.position for r in recorders_sorted
        if "".join(c for c in r.position if c.isalnum() or c in ("-", "_")).lower()
        not in CHANNEL_POSITION_ORDER
    })
    if unknown_positions and CHANNEL_POSITION_ORDER:
        print(f"  (warning) position(s) {unknown_positions} aren't in CHANNEL_POSITION_ORDER "
              f"{CHANNEL_POSITION_ORDER} - they're placed after the known positions and sorted "
              f"alphabetically among themselves.")


async def live_classify_loop(recorders, project_id, api_key, window_ms, stride_ms, category):
    recorders_sorted = sorted(recorders, key=channel_position_sort_key)
    _warn_unknown_positions(recorders_sorted)
    ch_headers = channel_headers_for(recorders_sorted)

    window_samples = int(round(window_ms / 1000 * SAMPLING_RATE))
    stride_samples = int(round(stride_ms / 1000 * SAMPLING_RATE))

    loop = asyncio.get_event_loop()
    busy = False           # True while a classify call is in flight
    next_window_start = 0  # sample index (in the shortest device's buffer) where the next window begins
    window_num = 0
    stop_event = asyncio.Event()

    def on_classify_done(task, win_num, t_sent):
        nonlocal busy
        busy = False
        latency = time.time() - t_sent
        try:
            result = task.result()
        except Exception as e:
            print(f"  window #{win_num}: classification failed ({e})")
            return
        classifications = result.get("classifications")
        if not classifications:
            print(f"  window #{win_num}: (no classification in response - check impulse is trained)")
            return
        block = classifications[0]
        windows = block.get("result") or []
        if not windows:
            print(f"  window #{win_num}: no window in result (sample may be shorter than "
                  f"the impulse's window size)")
            return
        scores = windows[0]
        if isinstance(scores, dict) and scores:
            best_label, best_score = max(scores.items(), key=lambda kv: kv[1])
            others = ", ".join(f"{k}={v:.2f}" for k, v in sorted(scores.items(), key=lambda kv: -kv[1]) if k != best_label)
            print(f"  window #{win_num} [{latency:.1f}s round trip] -> {best_label} ({best_score:.2f})   ({others})")
        else:
            print(f"  window #{win_num} [{latency:.1f}s round trip] -> {scores}")

    print(
        f"\nStreaming and classifying live - window={window_ms}ms, stride={stride_ms}ms, "
        f"channels={ch_headers}. Each prediction lags behind the live movement by roughly "
        f"the cloud round-trip time (shown in brackets). Press Enter to stop.\n"
    )

    async def watch_input():
        await loop.run_in_executor(None, input)
        stop_event.set()

    input_task = asyncio.ensure_future(watch_input())

    while not stop_event.is_set():
        avail = min(len(r.rows) for r in recorders_sorted)
        window_end = next_window_start + window_samples
        if avail < window_end:
            await asyncio.sleep(0.05)
            continue

        window_num += 1
        if busy:
            print(f"  window #{window_num}: skipped (still waiting on previous classification)")
        else:
            start, end = next_window_start, window_end
            rows = []
            for i in range(start, end):
                row = [recorders_sorted[0].rows[i][0]]
                for r in recorders_sorted:
                    row.extend(r.rows[i][2:])
                rows.append(row)

            busy = True
            t_sent = time.time()
            task = asyncio.ensure_future(loop.run_in_executor(
                None, classify_rows, rows, ch_headers, project_id, api_key,
                category, f"live_win{window_num}", False, SAMPLING_RATE,
            ))
            task.add_done_callback(lambda t, n=window_num, ts=t_sent: on_classify_done(t, n, ts))

        next_window_start += stride_samples

    input_task.cancel()


async def main():
    ap = argparse.ArgumentParser(description="Real-time streaming classification against Edge Impulse.")
    ap.add_argument("--project_id", type=int, required=True)
    ap.add_argument("--api_key", type=str, default=os.environ.get("EI_CLASS_KEY"),
                     help="Studio API key (Ingestion + dev access). Defaults to the EI_CLASS_KEY env var.")
    ap.add_argument("--window_ms", type=int, default=1000,
                     help="Window length in ms sent per classification (match your impulse's "
                          "Window size in Studio - default 1000).")
    ap.add_argument("--stride_ms", type=int, default=None,
                     help="How often a new window starts, in ms (match your impulse's Window "
                          "increase). Defaults to the same value as --window_ms (non-overlapping).")
    ap.add_argument("--category", type=str, default="testing", choices=["training", "testing"],
                     help="Ingestion bucket used for the temporary per-window uploads (default: testing).")
    args = ap.parse_args()

    if not args.api_key:
        print("Error: no API key given. Pass --api_key or set the EI_CLASS_KEY env var.")
        sys.exit(1)
    stride_ms = args.stride_ms if args.stride_ms is not None else args.window_ms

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
        await live_classify_loop(recorders, args.project_id, args.api_key, args.window_ms, stride_ms, args.category)
    finally:
        print("\nStopping and disconnecting...")
        await asyncio.gather(*(r.stop_and_disconnect() for r in recorders))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)