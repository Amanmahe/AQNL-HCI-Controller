"""
classify_sample.py
-------------------
Sends a merged, filtered EMG window (same shape as the CSVs
record_gesture.py writes) to Edge Impulse and gets a prediction back -
the model runs on Edge Impulse's servers, not on this machine. Nothing
to download or deploy locally.

This is a TWO-STEP process against two different Edge Impulse services:

  1. INGESTION API (https://ingestion.edgeimpulse.com/...) - the same
     service record_gesture.py already uploads to. We upload the window
     as a normal sample (into the "testing" category by default, so it
     doesn't get mixed into your training set).
  2. STUDIO API (https://studio.edgeimpulse.com/v1/api/...) - once the
     sample exists in your project, we look up its numeric sample ID
     and call the classify endpoint, which runs your project's CURRENT
     impulse (DSP + trained model) against that sample and returns the
     prediction(s).

By default the uploaded sample is deleted again after classifying (pass
--keep-sample to leave it in your project) so repeated live-classification
calls don't slowly fill up your dataset with one-off inference requests.

Two ways to use it:

  A) CLI, classifying an existing CSV file (e.g. one of the merged trial
     CSVs record_gesture.py already wrote, or a hand-trimmed window of
     one):
        python classify_sample.py --project_id 123456 --csv path/to/window.csv

  B) As a library, classifying an in-memory window straight out of a
     live recording loop (rows already filtered, same layout record_gesture.py
     builds internally) without ever touching disk:
        from classify_sample import classify_rows
        result = classify_rows(rows, channel_headers, project_id, api_key)

Either way the CSV/rows must have a "timestamp" column first, followed by
one column per EMG channel (counter columns, if present, are stripped
automatically - Edge Impulse's CSV ingestion only wants timestamp + real
sensor channels, see the CSV format docs).

Usage:
    export EI_CLASS_KEY=ei_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    python classify_sample.py --project_id 123456 --csv fist_trial1_..._merged_....csv

    # keep the uploaded sample in the project afterwards
    python classify_sample.py --project_id 123456 --csv window.csv --keep-sample

NOTE on the API key: this uses the EI_CLASS_KEY env var (or --api_key),
deliberately DIFFERENT from EI_API_KEY, which record_gesture.py already
uses for the ingestion-only key. Keeping them separate means exporting
one doesn't silently clobber the other in your shell - use the key with
Studio ("Ingestion + dev...") access here, not the ingestion-only one
(the classify/raw-data lookup endpoints this script calls aren't covered
by an ingestion-only key).

Requires: requests  (pip install requests)
"""

import argparse
import csv as csv_module
import io
import json
import os
import sys
import threading
import time

import requests

STUDIO_BASE = "https://studio.edgeimpulse.com/v1/api"
INGESTION_URL = "https://ingestion.edgeimpulse.com"

# Must match record_gesture.py's SAMPLING_RATE. Used only to generate a
# clean, strictly-increasing synthetic timestamp column below - see the
# note in _rows_to_csv_bytes() for why the real captured timestamps can't
# be used directly.
SAMPLING_RATE = 500


def _studio_headers(api_key):
    return {"x-api-key": api_key, "Content-Type": "application/json"}


def _check(resp, what):
    try:
        body = resp.json()
    except ValueError:
        raise RuntimeError(f"{what}: non-JSON response ({resp.status_code}): {resp.text[:300]}")
    if resp.status_code != 200 or not body.get("success", False):
        raise RuntimeError(f"{what} failed [{resp.status_code}]: {body.get('error', resp.text[:300])}")
    return body


def _rows_to_csv_bytes(rows, channel_headers, sampling_rate=SAMPLING_RATE):
    """rows: list of [timestamp, ch1, ch2, ...]. Only timestamp + channel
    columns go out - no counters, no extra metadata columns; that's what
    Edge Impulse's CSV ingestion format expects.

    IMPORTANT: the incoming timestamp (rows[i][0]) is NOT used as-is. In
    record_gesture.py, handle_notify() stamps every sample in one BLE
    packet (SAMPLES_PER_PACKET=20) with the SAME time.time() call, so
    that column has long runs of identical values whether it came
    straight off a live device or out of a saved merged CSV. Edge
    Impulse's ingestion parser rejects that with "Could not determine
    frequency, the timestamp column should contain increasing numbers" -
    and short uploads (a single ~1s classification window) hit this
    reliably, since there's no long tail of packets for its heuristic to
    paper over.

    Since the true hardware sampling rate is already known, there's no
    need to infer it from noisy capture times at all: this generates a
    clean synthetic timestamp at exactly that fixed interval (0, 2, 4,
    ... ms for 500Hz) instead - strictly increasing and exactly correct.
    Mirrors the same fix already applied in record_gesture.py's
    upload_to_edge_impulse().
    """
    interval_ms = 1000.0 / sampling_rate
    buf = io.StringIO()
    w = csv_module.writer(buf)
    w.writerow(["timestamp"] + list(channel_headers))
    for i, row in enumerate(rows):
        ts_ms = int(round(i * interval_ms))
        w.writerow([ts_ms] + list(row[1:]))
    return buf.getvalue().encode("utf-8")


def upload_for_classification(csv_bytes, filename, api_key, category="testing", label="classify"):
    """Upload one sample via the ingestion API and return the filename
    Edge Impulse actually stored it under (it may get a unique suffix
    appended - see x-add-date-id below), which we then use to look up
    the sample's numeric ID."""
    url = f"{INGESTION_URL}/api/{category}/files"
    headers = {
        "x-api-key": api_key,
        "x-label": label,
        "x-add-date-id": "1",  # avoid collisions if this filename was used before
    }
    resp = requests.post(
        url, headers=headers,
        files={"data": (filename, csv_bytes, "text/csv")},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Ingestion upload failed [{resp.status_code}]: {resp.text[:300]}")
    return resp


def find_sample_id_by_filename(project_id, filename_stem, api_key, category="testing",
                                retries=15, retry_delay=0.4):
    """The sample doesn't necessarily show up in Studio's raw-data list
    the instant the ingestion upload call returns (there's a short
    processing delay), so poll a few times. filename_stem should be the
    filename WITHOUT its extension (Edge Impulse strips it internally)."""
    url = f"{STUDIO_BASE}/{project_id}/raw-data"
    for attempt in range(retries):
        resp = requests.get(
            url, headers=_studio_headers(api_key),
            params={"category": category, "filename": filename_stem},
            timeout=30,
        )
        body = _check(resp, "Looking up uploaded sample")
        samples = body.get("samples", [])
        matches = [s for s in samples if s.get("filename", "").startswith(filename_stem)]
        if matches:
            # Most recently added match, in case of stale duplicates.
            matches.sort(key=lambda s: s.get("added", ""), reverse=True)
            return matches[0]["id"]
        time.sleep(retry_delay)
    raise RuntimeError(
        f"Could not find sample '{filename_stem}' in project {project_id} after "
        f"{retries} attempts - the ingestion upload may have failed silently, or "
        f"processing is taking longer than usual."
    )


def classify(project_id, sample_id, api_key):
    """Run the project's current impulse against this sample, server-side,
    and return the result synchronously.

    NOTE: uses the v1 classify endpoint (/api/{projectId}/classify/{sampleId}),
    NOT v2. Edge Impulse's docs point to v2 as the "current" endpoint, but
    v2 is actually job-based (you POST to start a job, then poll a separate
    job-result endpoint for it) - a plain GET against v2 404s ("Cannot GET"),
    which is what you'll see if this ever gets changed back. v1 is marked
    deprecated but is still live and synchronous - one GET, one response -
    which is what we want for both one-off and live/streaming classification
    here. If Edge Impulse ever actually removes v1, switch this to POST
    v2 + poll the job result endpoint instead.
    """
    url = f"{STUDIO_BASE}/{project_id}/classify/{sample_id}"
    resp = requests.get(url, headers=_studio_headers(api_key), timeout=60)
    return _check(resp, "Classifying sample")


def delete_sample(project_id, sample_id, api_key):
    url = f"{STUDIO_BASE}/{project_id}/raw-data/{sample_id}"
    resp = requests.delete(url, headers=_studio_headers(api_key), timeout=30)
    try:
        _check(resp, "Deleting sample")
    except RuntimeError as e:
        print(f"  (warning) couldn't clean up uploaded sample {sample_id}: {e}")


def summarize_result(result):
    """Pretty-print the (v1) classify response.

    Response shape: result["classifications"] is a list with one entry per
    LEARNING BLOCK (usually just one - your classifier). Each entry has a
    "result" field that's a list with one entry per WINDOW the sliding
    window pass extracted from the sample (for a single ~1s window sized
    to match your impulse, that's normally just one). Each window's entry
    is a label -> score dict.
    """
    classifications = result.get("classifications")
    if not classifications:
        print("  Raw result:")
        print(json.dumps(result, indent=2))
        return

    for block in classifications:
        block_name = block.get("learnBlock", {}).get("name", "block")
        windows = block.get("result") or []
        if not windows:
            print(f"  [{block_name}] no windows in result - check the sample is long "
                  f"enough for your impulse's window size.")
            continue
        for i, scores in enumerate(windows):
            if isinstance(scores, dict) and scores:
                best_label, best_score = max(scores.items(), key=lambda kv: kv[1])
                others = ", ".join(f"{k}={v:.3f}" for k, v in
                                    sorted(scores.items(), key=lambda kv: -kv[1]) if k != best_label)
                print(f"  [{block_name}] window {i}: {best_label} ({best_score:.3f})   ({others})")
            else:
                print(f"  [{block_name}] window {i}: {scores}")


def classify_rows(rows, channel_headers, project_id, api_key, category="testing",
                   filename_hint="live_segment", keep_sample=False, sampling_rate=SAMPLING_RATE):
    """Library entry point: classify an in-memory window without touching
    disk. rows: list of [timestamp, ch1, ch2, ...]. Returns the parsed
    classify response dict."""
    csv_bytes = _rows_to_csv_bytes(rows, channel_headers, sampling_rate=sampling_rate)
    ts_tag = time.strftime("%Y%m%d-%H%M%S")
    fname_stem = f"{filename_hint}_{ts_tag}"
    upload_for_classification(csv_bytes, fname_stem + ".csv", api_key, category=category)
    sample_id = find_sample_id_by_filename(project_id, fname_stem, api_key, category=category)
    result = classify(project_id, sample_id, api_key)
    if not keep_sample:
        # Fire-and-forget: don't make the caller wait on cleanup before
        # seeing the prediction. A failed/slow delete here just means one
        # extra leftover sample in your dataset, not a wrong result.
        threading.Thread(
            target=delete_sample, args=(project_id, sample_id, api_key), daemon=True,
        ).start()
    return result


def main():
    ap = argparse.ArgumentParser(
        description="Upload a CSV window and classify it via the Edge Impulse Studio API "
                    "(model runs server-side on Edge Impulse, not locally)."
    )
    ap.add_argument("--project_id", type=int, required=True)
    ap.add_argument("--api_key", type=str, default=os.environ.get("EI_CLASS_KEY"),
                     help="Studio API key (needs Studio access, not the ingestion-only key). "
                          "Defaults to the EI_CLASS_KEY env var.")
    ap.add_argument("--csv", type=str, required=True,
                     help="Path to a CSV with a timestamp column followed by channel columns "
                          "(counter_* columns, if present, are stripped automatically).")
    ap.add_argument("--category", type=str, default="testing", choices=["training", "testing"],
                     help="Which ingestion bucket to upload into before classifying (default: testing).")
    ap.add_argument("--keep-sample", action="store_true",
                     help="Don't delete the uploaded sample from the project after classifying.")
    ap.add_argument("--sampling_rate", type=int, default=SAMPLING_RATE,
                     help=f"Hardware sampling rate in Hz, used to generate synthetic timestamps "
                          f"(must match record_gesture.py's SAMPLING_RATE - default {SAMPLING_RATE}).")
    args = ap.parse_args()

    if not args.api_key:
        print("Error: no API key given. Pass --api_key or set the EI_CLASS_KEY env var.")
        sys.exit(1)

    with open(args.csv, newline="") as f:
        reader = csv_module.reader(f)
        header = next(reader)
        data_rows = [row for row in reader]

    # Strip anything that isn't the timestamp or a real EMG channel column
    # (e.g. record_gesture.py's counter_dev1_<position> columns).
    keep_idx = [i for i, h in enumerate(header) if i == 0 or not h.startswith("counter_")]
    channel_headers = [header[i] for i in keep_idx[1:]]
    rows = [[row[i] for i in keep_idx] for row in data_rows]

    print(f"Loaded {len(rows)} rows, {len(channel_headers)} channel(s): {channel_headers}")
    print("Uploading and classifying (model runs on Edge Impulse's servers)...")

    result = classify_rows(
        rows, channel_headers, args.project_id, args.api_key,
        category=args.category,
        filename_hint=os.path.splitext(os.path.basename(args.csv))[0],
        keep_sample=args.keep_sample,
        sampling_rate=args.sampling_rate,
    )

    print("\nClassification result:")
    summarize_result(result)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)