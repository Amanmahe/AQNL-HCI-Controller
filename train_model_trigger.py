"""
train_model_trigger.py
-----------------------
Triggers a retrain of your Edge Impulse project's model over the API,
instead of clicking "Train" in Studio by hand.

This talks to the STUDIO API (https://studio.edgeimpulse.com/v1/api/...),
which is a DIFFERENT service from the INGESTION API
(https://ingestion.edgeimpulse.com/...) that record_gesture.py already
uses to upload samples. Same API key works for both (Studio project ->
Dashboard -> Keys), but the base URL and purpose are different:
  - ingestion API  -> "here is new data, store it"
  - Studio API     -> "do something with my project" (train, deploy,
                       edit impulse, classify, etc.)

What this script does, in order:
  1. (optional, default on) find your project's learn block ID
     automatically by reading the impulse, so you don't have to look it
     up in Studio yourself.
  2. Kick off a "generate features" job (re-runs the DSP block over all
     your data) - skip with --skip-features if you haven't added new
     data since the last time features were generated.
  3. Kick off a "train Keras model" job.
  4. Poll both jobs until they finish, streaming each job's stdout to
     your terminal as it becomes available (same log you'd see in the
     Studio "Train" screen).
  5. Optionally (--deploy) also kick off a "build on-device model" job
     afterwards, if you want a ready-to-download artifact at the end
     too - though note the point of the companion classify_sample.py
     script is that you DON'T need to download/deploy anything to get
     predictions; Edge Impulse can run the model for you server-side.

Jobs run asynchronously on Edge Impulse's servers and count against your
project's normal compute-time usage, same as clicking "Train" in Studio
- this script doesn't do the training locally, it just triggers and
watches it.

Usage:
    export EI_CLASS_KEY=ei_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    python train_model_trigger.py --project_id 123456

    # skip DSP regeneration (data hasn't changed since last train)
    python train_model_trigger.py --project_id 123456 --skip-features

    # override training hyperparameters
    python train_model_trigger.py --project_id 123456 \
        --training-cycles 150 --learning-rate 0.0005

    # also build a downloadable model artifact once training finishes
    python train_model_trigger.py --project_id 123456 --deploy

NOTE on the API key: this uses the EI_CLASS_KEY env var (or --api_key),
deliberately DIFFERENT from EI_API_KEY, which record_gesture.py already
uses for the ingestion-only key. Keeping them separate means exporting
one doesn't silently clobber the other in your shell - use the key with
Studio ("Ingestion + dev...") access here, not the ingestion-only one.

Requires: requests  (pip install requests)
"""

import argparse
import json
import os
import sys
import time

import requests

STUDIO_BASE = "https://studio.edgeimpulse.com/v1/api"


def _headers(api_key):
    return {"x-api-key": api_key, "Content-Type": "application/json"}


def _check(resp, what):
    """Raise a clear error if a Studio API call didn't succeed. Studio API
    responses are JSON with a top-level "success" boolean - a 200 status
    code alone doesn't guarantee the operation actually worked."""
    try:
        body = resp.json()
    except ValueError:
        raise RuntimeError(f"{what}: non-JSON response ({resp.status_code}): {resp.text[:300]}")
    if resp.status_code != 200 or not body.get("success", False):
        raise RuntimeError(f"{what} failed [{resp.status_code}]: {body.get('error', resp.text[:300])}")
    return body


def get_default_learn_id(project_id, api_key):
    """Read the project's current impulse and return its first learning
    block's ID, so the caller doesn't have to hunt for it in Studio's UI.
    If your impulse has more than one learning block, pass --learn_id
    explicitly instead of relying on this."""
    impulse = _get_impulse(project_id, api_key)
    learn_blocks = impulse.get("learnBlocks", [])
    if not learn_blocks:
        raise RuntimeError(
            "No learning blocks found on this project's impulse - create/configure "
            "one in Studio first, or pass --learn_id explicitly."
        )
    if len(learn_blocks) > 1:
        ids = [b.get("id") for b in learn_blocks]
        print(f"  (note) multiple learning blocks found {ids} - using the first one "
              f"({ids[0]}). Pass --learn_id to pick a different one.")
    return learn_blocks[0]["id"]


def get_default_dsp_id(project_id, api_key):
    """Same idea as get_default_learn_id() but for the DSP (processing)
    block - generate-features needs to be told WHICH DSP block to
    regenerate (a project can technically have more than one), so this
    reads it straight from the impulse instead of requiring --dsp_id."""
    impulse = _get_impulse(project_id, api_key)
    dsp_blocks = impulse.get("dspBlocks", [])
    if not dsp_blocks:
        raise RuntimeError(
            "No processing (DSP) blocks found on this project's impulse - add one "
            "(e.g. Spectral Analysis) in Studio first, or pass --dsp_id explicitly."
        )
    if len(dsp_blocks) > 1:
        ids = [b.get("id") for b in dsp_blocks]
        print(f"  (note) multiple DSP blocks found {ids} - regenerating features for "
              f"all of them. Pass --dsp_id to regenerate just one.")
    return [b["id"] for b in dsp_blocks]


_impulse_cache = {}


def _get_impulse(project_id, api_key):
    if project_id not in _impulse_cache:
        url = f"{STUDIO_BASE}/{project_id}/impulse"
        resp = requests.get(url, headers=_headers(api_key), timeout=30)
        body = _check(resp, "Fetching impulse")
        _impulse_cache[project_id] = body.get("impulse", {})
    return _impulse_cache[project_id]


# Fields accepted by the train/keras job's request body (SetKerasParameterRequest).
# The GET .../training/keras/{learnId} response below includes extra
# read-only fields (trained, name, type, dependencies, defaultBatchSize,
# shape, ...) that the job endpoint will reject if echoed back - so when
# we resend the current config, we filter down to just these.
_KERAS_SETTABLE_FIELDS = {
    "mode", "minimumConfidenceRating", "selectedModelType", "script", "visualLayers",
    "trainingCycles", "learningRate", "batchSize", "trainTestSplit", "autoClassWeights",
    "useLearnedOptimizer", "augmentationPolicyImage", "augmentationPolicySpectrogram",
    "profileInt8", "skipEmbeddingsAndMemory", "akidaEdgeLearningConfig",
    "customValidationMetadataKey", "showAdvancedTrainingSettings",
    "showAugmentationTrainingSettings", "customParameters", "anomalyCapacity",
    "lastShownModelVariant", "blockParameters", "trainingProcessor",
    "assertGpuUsagePercentage",
}


def get_current_keras_config(project_id, learn_id, api_key):
    """Read the learn block's CURRENT training configuration. The
    train/keras job endpoint requires at least one settable property in
    its request body (an empty body fails with "Not updated configuration.
    No settable property found in body.") - so rather than guessing at
    values, we fetch what's already configured in Studio and resend it
    unchanged (with any --training-cycles/--learning-rate overrides
    layered on top), which starts training without altering any setting
    you didn't explicitly ask to change."""
    url = f"{STUDIO_BASE}/{project_id}/training/keras/{learn_id}"
    resp = requests.get(url, headers=_headers(api_key), timeout=30)
    body = _check(resp, "Fetching current Keras config")
    return {k: v for k, v in body.items() if k in _KERAS_SETTABLE_FIELDS and v is not None}


def start_job(url, api_key, payload=None):
    resp = requests.post(url, headers=_headers(api_key), json=payload or {}, timeout=30)
    body = _check(resp, f"Starting job at {url}")
    return body["id"]


def poll_job(project_id, job_id, api_key, poll_interval=3, label="job"):
    """Block until the given job finishes, printing new stdout lines as
    they appear (same log output you'd see live in the Studio UI), and
    return the final status body. Raises if the job ends in failure."""
    status_url = f"{STUDIO_BASE}/{project_id}/jobs/{job_id}/status"
    stdout_url = f"{STUDIO_BASE}/{project_id}/jobs/{job_id}/stdout"
    printed_lines = 0

    print(f"  [{label}] job started (id={job_id}) - waiting for it to finish...")
    while True:
        # Pull any new log lines since the last poll.
        try:
            resp = requests.get(stdout_url, headers=_headers(api_key), timeout=30)
            body = resp.json()
            if body.get("success"):
                lines = [x["data"] for x in reversed(body.get("stdout", []))]
                for line in lines[printed_lines:]:
                    print(f"    [{label}] {line}")
                printed_lines = len(lines)
        except Exception:
            pass  # stdout is best-effort; don't let a hiccup here kill the poll loop

        resp = requests.get(status_url, headers=_headers(api_key), timeout=30)
        body = _check(resp, f"Polling {label} status")
        job = body.get("job", {})
        if job.get("finished"):
            if job.get("finishedSuccessful", True) is False:
                raise RuntimeError(f"[{label}] job {job_id} finished with an error - see log above.")
            print(f"  [{label}] finished successfully.")
            return job
        time.sleep(poll_interval)


def trigger_generate_features(project_id, api_key, dsp_id):
    url = f"{STUDIO_BASE}/{project_id}/jobs/generate-features"
    job_id = start_job(url, api_key, payload={"dspId": dsp_id})
    return poll_job(project_id, job_id, api_key, label="generate-features")


def trigger_train_keras(project_id, learn_id, api_key, training_cycles=None, learning_rate=None):
    url = f"{STUDIO_BASE}/{project_id}/jobs/train/keras/{learn_id}"
    # Start from the current config (see get_current_keras_config's docstring
    # for why an empty/partial body isn't accepted), then layer any
    # explicit overrides on top.
    payload = get_current_keras_config(project_id, learn_id, api_key)
    if training_cycles is not None:
        payload["trainingCycles"] = training_cycles
    if learning_rate is not None:
        payload["learningRate"] = learning_rate
    job_id = start_job(url, api_key, payload=payload)
    return poll_job(project_id, job_id, api_key, label="train-keras")


def trigger_build_ondevice_model(project_id, api_key, engine="tflite-eon"):
    url = f"{STUDIO_BASE}/{project_id}/jobs/build-ondevice-model"
    job_id = start_job(url, api_key, payload={"engine": engine})
    return poll_job(project_id, job_id, api_key, label="build-model")


def main():
    ap = argparse.ArgumentParser(description="Trigger an Edge Impulse retrain over the Studio API.")
    ap.add_argument("--project_id", type=int, required=True,
                     help="Your Edge Impulse project ID (shown in Studio's project dashboard/URL).")
    ap.add_argument("--api_key", type=str, default=os.environ.get("EI_CLASS_KEY"),
                     help="Studio/project API key (starts with 'ei_', needs Studio access - not "
                          "the ingestion-only key). Defaults to the EI_CLASS_KEY env var.")
    ap.add_argument("--learn_id", type=int, default=None,
                     help="Learning block ID to train. If omitted, auto-detected from the impulse.")
    ap.add_argument("--dsp_id", type=int, default=None,
                     help="DSP (processing) block ID to regenerate features for. If omitted, "
                          "auto-detected from the impulse (all DSP blocks, if more than one).")
    ap.add_argument("--skip-features", action="store_true",
                     help="Skip the 'generate features' (DSP) job and go straight to training - "
                          "only safe if no new/changed data has been added since features were "
                          "last generated.")
    ap.add_argument("--training-cycles", type=int, default=None,
                     help="Override number of training cycles (epochs).")
    ap.add_argument("--learning-rate", type=float, default=None,
                     help="Override learning rate.")
    ap.add_argument("--deploy", action="store_true",
                     help="After training succeeds, also trigger a 'build on-device model' job "
                          "(produces a downloadable model artifact). Not needed if you're only "
                          "going to classify via the Studio API - see classify_sample.py.")
    args = ap.parse_args()

    if not args.api_key:
        print("Error: no API key given. Pass --api_key or set the EI_CLASS_KEY env var.")
        sys.exit(1)

    learn_id = args.learn_id
    if learn_id is None:
        print("No --learn_id given - looking it up from the project's impulse...")
        learn_id = get_default_learn_id(args.project_id, args.api_key)
        print(f"  Using learn block ID {learn_id}.")

    dsp_ids = [args.dsp_id] if args.dsp_id is not None else None
    if dsp_ids is None:
        print("No --dsp_id given - looking it up from the project's impulse...")
        dsp_ids = get_default_dsp_id(args.project_id, args.api_key)
        print(f"  Using DSP block ID(s) {dsp_ids}.")

    t0 = time.time()

    if not args.skip_features:
        print("\n--- Step 1/2: regenerating DSP features ---")
        for dsp_id in dsp_ids:
            trigger_generate_features(args.project_id, args.api_key, dsp_id)
    else:
        print("\n--- Step 1/2: skipped (--skip-features) ---")

    print("\n--- Step 2/2: training model ---")
    trigger_train_keras(
        args.project_id, learn_id, args.api_key,
        training_cycles=args.training_cycles, learning_rate=args.learning_rate,
    )

    if args.deploy:
        print("\n--- Extra step: building on-device model artifact ---")
        trigger_build_ondevice_model(args.project_id, args.api_key)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s. The retrained model is now live in your project and will "
          f"be used by classify_sample.py (and Studio's Live classification) automatically - "
          f"no redeploy needed for server-side classification.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)