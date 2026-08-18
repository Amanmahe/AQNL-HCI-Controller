"""
download_model.py
------------------
Builds and downloads your Edge Impulse project's CURRENT model as a
ready-to-run Linux binary, over the Studio API - no clicking through
Studio's Deployment page needed.

Default target is Linux (AARCH64) -> produces a standalone .eim executable
(runnable with the edge_impulse_linux Python/Node SDKs, or directly from
the command line). This matches the Arduino Uno Q's Linux side (Qualcomm
QRB2210, quad-core 64-bit ARM Cortex-A53, Debian Linux) - NOT the STM32U585
real-time MCU side, which doesn't run Python/edge_impulse_linux at all.
Other Linux targets work too via --type, e.g.:
    runner-linux-aarch64       Linux (AARCH64)       engine: tflite   <- Arduino Uno Q
    runner-linux-x86_64        Linux (x86)           engine: tflite
    runner-linux-armv7         Linux (ARMv7)         engine: tflite
    zip                        C++ library (any OS)  engine: tflite / tflite-eon

This talks to the same Studio API as train_model_trigger.py (same base
URL, same EI_CLASS_KEY - the Studio/project key, NOT the ingestion-only
key). It does NOT retrain anything - it just packages whatever model is
CURRENTLY live in your project (i.e. whatever train_model_trigger.py last
trained). Run train_model_trigger.py first if you want fresh data
reflected in the download.

Usage:
    export EI_CLASS_KEY=ei_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    python download_model.py --project_id 1086115
    # -> builds runner-linux-aarch64 by default, ready to run on the Uno Q

    # pick int8 (quantized, smaller/faster) explicitly
    python download_model.py --project_id 1086115 --model_type int8

    # a different target (e.g. testing/building on an x86_64 laptop instead)
    python download_model.py --project_id 1086115 --type runner-linux-x86_64

Requires: requests  (pip install requests)
"""

import argparse
import os
import re
import sys
import time

import requests

STUDIO_BASE = "https://studio.edgeimpulse.com/v1/api"

# Targets that produce a single binary/eim file rather than a zip - used
# only to pick a sane fallback file extension if the server doesn't send
# a Content-Disposition header.
_RUNNER_TARGET_PREFIXES = ("runner-linux",)


def _headers(api_key, extra=None):
    h = {"x-api-key": api_key}
    if extra:
        h.update(extra)
    return h


def _check(resp, what):
    try:
        body = resp.json()
    except ValueError:
        raise RuntimeError(f"{what}: non-JSON response ({resp.status_code}): {resp.text[:300]}")
    if resp.status_code != 200 or not body.get("success", False):
        raise RuntimeError(f"{what} failed [{resp.status_code}]: {body.get('error', resp.text[:300])}")
    return body


def poll_job(project_id, job_id, api_key, poll_interval=3, label="build"):
    status_url = f"{STUDIO_BASE}/{project_id}/jobs/{job_id}/status"
    stdout_url = f"{STUDIO_BASE}/{project_id}/jobs/{job_id}/stdout"
    printed_lines = 0

    print(f"  [{label}] job started (id={job_id}) - waiting for it to finish...")
    while True:
        try:
            resp = requests.get(stdout_url, headers=_headers(api_key), timeout=30)
            body = resp.json()
            if body.get("success"):
                lines = [x["data"] for x in reversed(body.get("stdout", []))]
                for line in lines[printed_lines:]:
                    print(f"    [{label}] {line}")
                printed_lines = len(lines)
        except Exception:
            pass

        resp = requests.get(status_url, headers=_headers(api_key), timeout=30)
        body = _check(resp, f"Polling {label} status")
        job = body.get("job", {})
        if job.get("finished"):
            if job.get("finishedSuccessful", True) is False:
                raise RuntimeError(f"[{label}] job {job_id} finished with an error - see log above.")
            print(f"  [{label}] finished successfully.")
            return job
        time.sleep(poll_interval)


def trigger_build(project_id, api_key, deploy_type, engine, model_type=None):
    """POST /jobs/build-ondevice-model?type=<deploy_type>  body: {engine[, modelType]}"""
    url = f"{STUDIO_BASE}/{project_id}/jobs/build-ondevice-model"
    payload = {"engine": engine}
    if model_type:
        payload["modelType"] = model_type
    resp = requests.post(
        url, headers=_headers(api_key, {"Content-Type": "application/json"}),
        params={"type": deploy_type}, json=payload, timeout=30,
    )
    body = _check(resp, "Starting build-ondevice-model job")
    return body["id"]


def download_build(project_id, api_key, deploy_type, engine, model_type, out_dir):
    """GET /deployment/download?type=...&engine=...&modelType=...  -> save the binary."""
    url = f"{STUDIO_BASE}/{project_id}/deployment/download"
    params = {"type": deploy_type, "engine": engine}
    if model_type:
        params["modelType"] = model_type

    resp = requests.get(url, headers=_headers(api_key), params=params, timeout=120, stream=True)
    if resp.status_code != 200:
        # Error responses here are JSON, unlike the success (binary) case.
        try:
            err = resp.json().get("error", resp.text[:300])
        except ValueError:
            err = resp.text[:300]
        raise RuntimeError(f"Download failed [{resp.status_code}]: {err}")

    # Prefer the filename the server suggests.
    fname = None
    cd = resp.headers.get("Content-Disposition", "")
    m = re.search(r'filename="?([^";]+)"?', cd)
    if m:
        fname = m.group(1).strip()
    if not fname:
        ext = ".eim" if deploy_type.startswith(_RUNNER_TARGET_PREFIXES) else ".zip"
        ts_tag = time.strftime("%Y%m%d-%H%M%S")
        fname = f"model_{deploy_type}_{ts_tag}{ext}"

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, fname)
    total = 0
    with open(out_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
                total += len(chunk)

    # .eim runner binaries need the execute bit set to run directly.
    if out_path.endswith(".eim"):
        os.chmod(out_path, 0o755)

    print(f"  Saved {total / 1024:.1f} KB -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(
        description="Build and download an Edge Impulse project's current model as a Linux binary."
    )
    ap.add_argument("--project_id", type=int, required=True)
    ap.add_argument("--api_key", type=str, default=os.environ.get("EI_CLASS_KEY"),
                     help="Studio/project API key (starts with 'ei_'). Defaults to EI_CLASS_KEY env var.")
    ap.add_argument("--type", dest="deploy_type", default="runner-linux-aarch64",
                     help="Deployment target format, e.g. runner-linux-aarch64 (default - matches "
                          "the Arduino Uno Q's Qualcomm QRB2210, a 64-bit ARM Cortex-A53 running "
                          "Debian Linux), runner-linux-x86_64, runner-linux-armv7, zip. Full list "
                          "via GET /v1/api/{project_id}/deployment/targets.")
    ap.add_argument("--engine", type=str, default="tflite",
                     help="Inference engine (default 'tflite' - the only one supported by the "
                          "runner-linux-* targets). Use 'tflite-eon' for the 'zip' C++ library target.")
    ap.add_argument("--model_type", type=str, default=None, choices=["int8", "float32", "akida"],
                     help="Which trained variant to package (default: whatever's set in the "
                          "Keras/learning block, usually int8).")
    ap.add_argument("--out_dir", type=str, default="downloaded_model",
                     help="Local folder to save the downloaded file into (default: ./downloaded_model).")
    args = ap.parse_args()

    if not args.api_key:
        print("Error: no API key given. Pass --api_key or set the EI_CLASS_KEY env var.")
        sys.exit(1)

    print(f"--- Step 1/2: building '{args.deploy_type}' (engine={args.engine}"
          f"{', modelType=' + args.model_type if args.model_type else ''}) ---")
    job_id = trigger_build(args.project_id, args.api_key, args.deploy_type, args.engine, args.model_type)
    poll_job(args.project_id, job_id, args.api_key, label="build")

    print("\n--- Step 2/2: downloading build artefact ---")
    out_path = download_build(
        args.project_id, args.api_key, args.deploy_type, args.engine, args.model_type, args.out_dir
    )

    print(f"\nDone. Model saved to: {out_path}")
    if out_path.endswith(".eim"):
        print("This is a standalone Linux executable. Run it with the edge_impulse_linux Python/Node "
              "SDK, or directly, e.g.:\n"
              f"    ./{os.path.basename(out_path)} --help")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
