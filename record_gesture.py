"""
record_gesture.py
------------------
Records EMG data from two NPG-Lite BLE devices worn on the SAME arm
(opposite sides), applies a Notch (mains hum) filter followed by an EMG
bandpass filter to each channel in real time, and saves the FILTERED data
(not raw) as ONE merged multi-channel CSV per trial — ready to be used as
training data for a gesture classifier (fist, pinch, flexion, extension,
etc.).

The two devices' channels are merged side-by-side, sample-index-aligned
(both are told to start streaming at the same instant), so a trial with
two 3-channel boards produces one 6-channel row per sample: dev1's
channels first, then dev2's, in the order you pick them at startup.

Filter coefficients are ported directly from the TypeScript Notch / EXGFilter
classes (Upside Down Labs Chords filters).

IMPORTANT — sampling rate mismatch:
  The firmware samples at SAMP_RATE = 1000 Hz per channel, but the ported
  filter coefficients only exist for 250 Hz and 500 Hz (that's what scipy
  generated them for). This script defaults to SAMPLING_RATE = 500 below.
  If your firmware is actually streaming at 1000 Hz, either:
    (a) change firmware SAMP_RATE to 500.0 to match, or
    (b) generate new 1000 Hz coefficients with scipy.signal.butter/iirnotch
        and add a 1000 Hz branch to both filter classes.
  Using mismatched coefficients will filter the wrong frequencies.

Beep cue (repeated go/stop signal):
  For active gestures (anything other than 'rest'), one recording (up to
  MAX_RECORD_SECONDS) contains MANY short reps, not one long hold: streaming
  starts, then each rep is a single higher-pitched beep ("go" - start the
  gesture now), a hold of a RANDOM duration between GESTURE_HOLD_MIN_SEC and
  GESTURE_HOLD_MAX_SEC (drawn fresh for every rep, so the hold length isn't
  predictable), then a double lower-pitched beep ("stop" - relax now), then
  a relax gap before the next rep. Randomizing the hold duration (instead of
  a fixed length) discourages anticipating the stop cue and counting/timing
  it instead of actually listening for it. You still never have to guess how
  long to hold - the stop cue tells you. Every rep's go/stop timestamps are
  saved, and only the window between them (minus a little reaction time
  right after "go") is kept as training data for that gesture. Everything
  else in the recording (the relax time between reps, the reaction-time
  sliver right after each "go") is discarded rather than mislabeled - that's
  what was causing rest and gesture data to bleed into each other before.

  'rest' recordings are simpler: one "go" beep, then the whole rest of the
  trial is valid (no reps or "stop" cue needed - you're just holding still
  throughout).

Edge Impulse (optional, --ei_upload):
  When turned on, each rep's clean go->stop segment is uploaded to your
  Edge Impulse project LIVE - the instant its stop-beep fires (or, for
  'rest', the instant recording ends) - rather than being batched up and
  sent after the whole trial finishes. See _upload_segment_live() and the
  EI_* constants below for setup details.

Folder structure produced:

    training_data/
        dataset_index.json         <- the ONE index: every subject, every
                                       gesture, every session, with an
                                       include_in_training true/false flag
        <subject_name>/
            fist/
                fist_trial1_merged_DADA-DACE.csv
                fist_trial1_merged_DADA-DACE.beep.json
                fist_trial2_merged_DADA-DACE.csv
                fist_trial2_merged_DADA-DACE.beep.json
            pinch/
                pinch_trial1_merged_DADA-DACE.csv
                pinch_trial1_merged_DADA-DACE.beep.json
                ...

The subject name is asked for interactively at startup, so different
people's trials are kept in separate folders and never mixed together.

dataset_index.json tracks, per subject and gesture, how many recording
sessions exist and how many clean/valid samples each has, plus an
"include_in_training" true/false flag per session. Sessions default to
true; use the 'sessions' command at the gesture-name prompt to review the
full breakdown and flip individual sessions to false (e.g. a trial where
an electrode slipped) without deleting the underlying CSV -
train_gesture_model.py reads this same file and skips any session flagged
false automatically, with no prompting.

Each merged CSV has columns: timestamp, counter_dev1_<position1>,
counter_dev2_<position2>, ch1_<position1>..ch3_<position1>,
ch4_<position2>..ch6_<position2> — all FILTERED values. Column ORDER is
pinned to CHANNEL_POSITION_ORDER (not to dev1/dev2 selection order), so
e.g. brachioradialis is always ch1-3 and flexor_carpi_ulnaris is always
ch4-6 in every trial, regardless of which board you pick first or which
one connects/scans first that run.

Each ".beep.json" sidecar records every beep's timestamp/sample index and
the resulting list of clean "segments" (sample ranges) that are actually
safe to train on. See merge_and_save() below for the exact fields.

Usage:
    python record_gesture.py
    python record_gesture.py --rep_interval 3.5 --gesture_hold_min 2.0 --gesture_hold_max 6.0   (slower pace)

Requires: bleak  (pip install bleak)
For a reliably audible beep, also install: pip install sounddevice numpy
(otherwise it falls back to system players like aplay/paplay/afplay, or the
terminal bell as a last resort, which many terminals mute by default).
"""

import argparse
import asyncio
import csv
import glob
import io
import json
import math
import os
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave

from bleak import BleakScanner, BleakClient

try:
    import requests
except ImportError:
    requests = None  # only required if --ei_upload is used; see upload_to_edge_impulse()

# ==============================
# BLE UUIDs (must match firmware)
# ==============================
DATA_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
CONTROL_CHAR_UUID = "0000ff01-0000-1000-8000-00805f9b34fb"
IMU_CHAR_UUID = "5a153fa9-7be0-400c-8ef8-d84502b31c4d"  # raw accel (notify only, see firmware imuTask())
DEVICE_NAME_PREFIX = "NPG-Lite-Band"

# One IMU sample on the wire is 7 bytes: 1 byte in-packet sample counter,
# then 3x signed int16 (big-endian - firmware packs with highByte()/
# lowByte()) for raw ax, ay, az. A single notification can carry a
# variable number of these back-to-back (however many samples the
# firmware's accel FIFO had ready), NOT a fixed batch size like EMG's
# SAMPLES_PER_PACKET.
IMU_SAMPLE_SIZE = 7
ACCEL_BUFFER_MAXLEN = 2000  # ~a few seconds at typical accel ODR; bounds memory for long sessions

SAMPLES_PER_PACKET = 20  # BLOCK_COUNT in firmware
OUTPUT_ROOT = "training_data"
REST_LABEL = "rest"  # baseline/no-movement class, always recorded first
MAX_RECORD_SECONDS = 60  # hard cap: recording auto-stops after this many seconds

# ---- Beep cue configuration ----
# For active gestures: streaming starts, then a beep repeats for up to
# MAX_RECORD_SECONDS. Each beep means "do it now": REACTION_DELAY_SEC right
# after the beep is still reaction time (auditory cue -> brain -> muscle),
# not a clean gesture sample, and after that comes the hold window - the
# time you're expected to actually hold the gesture in, before the double
# "stop" beep. That hold window is RANDOM, redrawn independently for every
# single rep from Uniform(GESTURE_HOLD_MIN_SEC, GESTURE_HOLD_MAX_SEC), so
# you can't anticipate the stop cue by counting - you have to actually wait
# for it. After "stop", REP_INTERVAL_SEC (+/- REP_INTERVAL_JITTER_SEC) of
# relax time passes before the next "go". Only the reaction-delay-to-stop
# window is kept for training; the reaction sliver and the relax time
# between beeps are discarded, which is what stops rest/gesture data from
# mixing together. All of these can be overridden from the command line,
# e.g. `python record_gesture.py --rep_interval 3.5 --gesture_hold_min 1.5
# --gesture_hold_max 5.0` if the default pace feels too fast to comfortably
# react to.
BEEP_COUNTDOWN_SEC = 2.0        # "get ready" pause before recording/reps begin
REACTION_DELAY_SEC = 0.3        # discarded window right after each beep
GESTURE_HOLD_MIN_SEC = 1.5      # shortest possible go->stop hold duration
GESTURE_HOLD_MAX_SEC = 5.0      # longest possible go->stop hold duration
REP_INTERVAL_SEC = 3.0          # average relax time between stop and next go
REP_INTERVAL_JITTER_SEC = 0.5   # +/- random jitter on the interval above
GO_BEEP_FREQ = 1000              # single, higher-pitched beep = "start now"
STOP_BEEP_FREQ = 550              # double, lower-pitched beep = "stop/relax now"

# ---- Filter configuration ----
SAMPLING_RATE = 500      # must be 250 or 500 (see note above)
ADC_BITS = "12"          # matches ADC_BITWIDTH_12 in firmware
NOTCH_TYPE = 1            # 1 = 48-52Hz (50Hz mains, India/EU), 2 = 58-62Hz (60Hz mains, US)
EMG_TYPE = 4               # fixed: 4 = EMG bandpass in EXGFilter

# ---- Edge Impulse upload (optional) ----
# Off by default - turn on with --ei_upload (and give a key via --ei_api_key
# or the EI_API_KEY env var - see EI_API_KEY below). When enabled, each
# rep's clean go->stop segment is uploaded LIVE, streamed to your Edge
# Impulse project the instant its stop-beep fires (or, for 'rest', the
# instant recording ends) - not batched up and sent after the whole trial
# finishes. See _upload_segment_live() near record_gesture() below.
# Uploads run as background asyncio tasks so they never delay the next
# rep's beep timing; record_gesture() waits for all of a trial's pending
# uploads to finish before moving on to the next trial. The local
# training_data/ CSV + beep.json pipeline is unaffected either way - EI
# upload is a parallel, optional add-on, not a replacement for it.
EI_INGESTION_URL = "https://ingestion.edgeimpulse.com"
# No hardcoded default on purpose - a shared fallback key here would mean
# anyone who runs this without setting their own key silently pushes data
# into (or fails against) somebody else's Edge Impulse project. Get your
# own ingestion API key from your project's Dashboard > Keys tab in
# Edge Impulse Studio, then pass it via --ei_api_key or the EI_API_KEY
# env var.
EI_API_KEY = os.environ.get("EI_API_KEY")        # your project's ingestion API key (starts with ei_...)
EI_UPLOAD_ENABLED = False                        # set via --ei_upload
EI_TEST_SPLIT = 0.0                              # 0.0-1.0: fraction of segments sent to "testing" instead of "training"

# ==============================
# Device identity
# ==============================
# Which physical boards to connect to, and which role (dev1/dev2, ...)
# each one plays, is chosen INTERACTIVELY at startup (see select_devices()
# below) rather than hardcoded here. This matters for two reasons:
#
#   1) BleakScanner.discover() order is NOT stable across runs (it depends
#      on scan timing / RSSI at that moment), so relying on "[0] = dev1,
#      [1] = dev2" from the scan output will silently swap devices between
#      sessions if you don't pin it down somehow.
#   2) Channel count matters for parsing the BLE payload correctly — if you
#      ever mix a 6-channel "Beast Playmate" board with 3-channel ones, a
#      wrong guess could silently feed the model the wrong number of
#      columns.
#
# select_devices() solves both: it shows every discovered device, lets you
# pick exactly which ones to use and in what dev1/dev2/... order (that
# order is remembered by MAC address so re-running the script and picking
# the same boards keeps them in the same role), and lets you confirm or
# override the guessed channel count for each.
DEVICE_ROLES_CACHE_FILENAME = ".device_roles_cache.json"  # remembers last session's picks, by MAC

# Alongside role (dev1/dev2/...) and channel count, select_devices() also
# asks which muscle/body POSITION each physical device is worn at (e.g. one
# board on the brachioradialis, the other on the flexor carpi ulnaris).
# This is purely a label — it doesn't change parsing — but it's stamped
# into the merged CSV's filename and into dataset_index.json so you can
# always tell which physical channel block came from which spot on the arm.
# COMMON_POSITIONS is just a quick-pick menu; you can always type a custom
# name instead (e.g. "biceps", "extensor_digitorum").
COMMON_POSITIONS = ["brachioradialis", "flexor_carpi_ulnaris", "other (type your own)"]

# Canonical COLUMN ORDER for the merged CSV, keyed by position - NOT by
# selection/connection order. merge_and_save() below sorts each trial's
# channels against THIS list, so e.g. brachioradialis is ALWAYS columns
# 1-3 and flexor_carpi_ulnaris is ALWAYS columns 4-6 in every merged CSV,
# no matter which physical board you happen to pick first at the device
# prompt, which order they connect in, or which one BLE happens to scan
# first that run. This is what makes "channel 1-3 = brachioradialis"
# actually TRUE across every session/subject instead of true-by-accident.
# Any position typed in that ISN'T in this list still works fine - it's
# just sorted alphabetically and placed after every position that IS
# listed here (with a printed warning, since an unrecognized position
# means you may have mistyped one you meant to reuse).
CHANNEL_POSITION_ORDER = ["brachioradialis", "flexor_carpi_ulnaris"]


# ==============================
# Filters (ported from filters.ts)
# ==============================
class NotchFilter:
    """50/60Hz mains notch filter. One instance PER CHANNEL (has internal state)."""

    def __init__(self):
        self.z1_1 = 0.0
        self.z2_1 = 0.0
        self.z1_2 = 0.0
        self.z2_2 = 0.0
        self.x_1 = 0.0
        self.x_2 = 0.0
        self.sampling_rate = 0

    def set_sampling_rate(self, sampling_rate: int):
        self.sampling_rate = sampling_rate

    def process(self, input_val: float, notch_type: int) -> float:
        if not notch_type:
            return input_val

        output = input_val

        if self.sampling_rate == 500:
            if notch_type == 1:  # 48-52 Hz
                self.x_1 = output - (-1.56858163 * self.z1_1) - (0.96424138 * self.z2_1)
                output = 0.96508099 * self.x_1 + -1.56202714 * self.z1_1 + 0.96508099 * self.z2_1
                self.z2_1 = self.z1_1
                self.z1_1 = self.x_1

                self.x_2 = output - (-1.61100358 * self.z1_2) - (0.96592171 * self.z2_2)
                output = 1.0 * self.x_2 + -1.61854514 * self.z1_2 + 1.0 * self.z2_2
                self.z2_2 = self.z1_2
                self.z1_2 = self.x_2

            elif notch_type == 2:  # 58-62 Hz
                self.x_1 = output - (-1.40810535 * self.z1_1) - (0.96443153 * self.z2_1)
                output = 0.96508099 * self.x_1 + (-1.40747202 * self.z1_1) + (0.96508099 * self.z2_1)
                self.z2_1 = self.z1_1
                self.z1_1 = self.x_1

                self.x_2 = output - (-1.45687509 * self.z1_2) - (0.96573127 * self.z2_2)
                output = 1.00000000 * self.x_2 + (-1.45839783 * self.z1_2) + (1.00000000 * self.z2_2)
                self.z2_2 = self.z1_2
                self.z1_2 = self.x_2

        elif self.sampling_rate == 250:
            if notch_type == 1:  # 48-52 Hz
                self.x_1 = output - (-0.53127491 * self.z1_1) - (0.93061518 * self.z2_1)
                output = 0.93137886 * self.x_1 + (-0.57635175 * self.z1_1) + 0.93137886 * self.z2_1
                self.z2_1 = self.z1_1
                self.z1_1 = self.x_1

                self.x_2 = output - (-0.66243374 * self.z1_2) - (0.93214913 * self.z2_2)
                output = 1.00000000 * self.x_2 + (-0.61881558 * self.z1_2) + 1.00000000 * self.z2_2
                self.z2_2 = self.z1_2
                self.z1_2 = self.x_2

            elif notch_type == 2:  # 58-62 Hz
                self.x_1 = output - (-0.05269865 * self.z1_1) - (0.93123336 * self.z2_1)
                output = 0.93137886 * self.x_1 + (-0.11711144 * self.z1_1) + 0.93137886 * self.z2_1
                self.z2_1 = self.z1_1
                self.z1_1 = self.x_1

                self.x_2 = output - (-0.18985625 * self.z1_2) - (0.93153034 * self.z2_2)
                output = 1.00000000 * self.x_2 + (-0.12573985 * self.z1_2) + 1.00000000 * self.z2_2
                self.z2_2 = self.z1_2
                self.z1_2 = self.x_2

        return output


class EXGFilter:
    """ECG/EOG/EEG/EMG bandpass filter bank. One instance PER CHANNEL (has internal state)."""

    def __init__(self):
        self.z1 = 0.0
        self.z2 = 0.0
        self.x1 = 0.0
        self.x2 = 0.0
        self.x3 = 0.0
        self.x4 = 0.0
        self.bits = None
        self.bits_points = 0
        self.sampling_rate = 0

    def set_bits(self, bits: str, sampling_rate: int):
        self.sampling_rate = sampling_rate
        self.bits = bits
        self.bits_points = 2 ** int(bits)

    def process(self, input_val: float, exg_type: int) -> float:
        if not exg_type:
            return input_val

        output = input_val
        ch_data = 0.0

        if self.sampling_rate == 500:
            if exg_type == 4:  # EMG, 70Hz
                self.x4 = output - (-0.82523238 * self.z1) - (0.29463653 * self.z2)
                output = 0.52996723 * self.x4 + -1.05993445 * self.z1 + 0.52996723 * self.z2
                self.z2 = self.z1
                self.z1 = self.x4
                ch_data = output
            # (ECG/EOG/EEG cases omitted here — add back from filters.ts if you need them)

        elif self.sampling_rate == 250:
            if exg_type == 4:  # EMG, 70Hz
                self.x4 = output - 0.22115344 * self.z1 - 0.18023207 * self.z2
                output = 0.23976966 * self.x4 + -0.47953932 * self.z1 + 0.23976966 * self.z2
                self.z2 = self.z1
                self.z1 = self.x4
                ch_data = output

        return ch_data


_beep_wav_cache = {}         # (freq, duration_ms) -> generated wav path, reused after first use
_warned_no_audio_backend = False  # only nag about missing audio once per run


def _generate_beep_wav(freq=1000, duration_ms=250, volume=0.5, sample_rate=44100):
    """Write a short sine-wave tone to a temp .wav file (no numpy needed -
    pure stdlib) and return its path, so it can be handed to a system audio
    player like `aplay`/`paplay`/`afplay`."""
    n_samples = int(sample_rate * duration_ms / 1000)
    fade_samples = max(1, int(sample_rate * 0.01))  # 10ms fade in/out, avoids clicks
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="gesture_beep_")
    os.close(fd)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            fade = min(1.0, i / fade_samples, (n_samples - i) / fade_samples)
            sample = volume * fade * math.sin(2 * math.pi * freq * i / sample_rate)
            frames += struct.pack("<h", int(sample * 32767))
        wf.writeframes(bytes(frames))
    return path


def _get_beep_wav(freq, duration_ms):
    key = (freq, duration_ms)
    path = _beep_wav_cache.get(key)
    if path is None or not os.path.exists(path):
        path = _generate_beep_wav(freq=freq, duration_ms=duration_ms)
        _beep_wav_cache[key] = path
    return path


def play_beep(freq=1000, duration_ms=250):
    """Play a short, clearly audible beep. Tries several backends in order
    and only falls back to the (often silent/muted) terminal bell if
    nothing else works. If you genuinely can't hear any beep, install one
    of:
        pip install sounddevice numpy      (cross-platform, most reliable)
        sudo apt install alsa-utils        (Linux -> gives you `aplay`)
        sudo apt install pulseaudio-utils  (Linux -> gives you `paplay`)
    """
    global _warned_no_audio_backend
    system = platform.system()

    # 1) Windows native beep - no extra deps needed.
    if system == "Windows":
        try:
            import winsound
            winsound.Beep(freq, duration_ms)
            return
        except Exception:
            pass

    # 2) sounddevice + numpy, if installed - cross-platform and reliable.
    try:
        import numpy as np
        import sounddevice as sd
        sr = 44100
        t = np.linspace(0, duration_ms / 1000, int(sr * duration_ms / 1000), False)
        tone = 0.5 * np.sin(2 * np.pi * freq * t)
        sd.play(tone, sr)
        sd.wait()
        return
    except Exception:
        pass

    # 3) Play a generated WAV through whatever system player is available
    # (macOS `afplay`, Linux `paplay`/`aplay`). Most Linux desktops already
    # have one of these installed. Cached per (freq, duration_ms) so the
    # go/stop cues (different pitches) don't collide on one cached file.
    player = None
    if system == "Darwin" and shutil.which("afplay"):
        player = ["afplay"]
    elif shutil.which("paplay"):
        player = ["paplay"]
    elif shutil.which("aplay"):
        player = ["aplay", "-q"]
    if player:
        try:
            wav_path = _get_beep_wav(freq, duration_ms)
            subprocess.run(player + [wav_path], check=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except Exception:
            pass

    # 4) Last resort: terminal bell. Unreliable - many terminals mute it by
    # default and it won't play at all over some SSH sessions or inside IDE
    # consoles, which is almost certainly why you're not hearing anything.
    sys.stdout.write("\a")
    sys.stdout.flush()
    if not _warned_no_audio_backend:
        _warned_no_audio_backend = True
        print(
            "\n  (warning) No working audio backend found (winsound/sounddevice/"
            "aplay/paplay/afplay) - falling back to the terminal bell, which most "
            "terminals mute by default. If you can't hear the beeps, run:\n"
            "    pip install sounddevice numpy\n"
            "  or install `alsa-utils`/`pulseaudio-utils` (Linux) so a real "
            "sound plays.\n"
        )


def play_go_cue():
    """Single, higher-pitched beep: 'do the gesture now'."""
    play_beep(freq=GO_BEEP_FREQ, duration_ms=250)


def play_stop_cue():
    """Double, lower-pitched beep: 'stop / relax now' - audibly distinct
    from the single go cue so you don't have to guess how long to hold."""
    play_beep(freq=STOP_BEEP_FREQ, duration_ms=150)
    time.sleep(0.09)
    play_beep(freq=STOP_BEEP_FREQ, duration_ms=150)


def channels_from_name(name: str) -> int:
    """Infer channel count from advertised device name."""
    if "6CH" in name:
        return 6
    return 3


class DeviceRecorder:
    """Handles one BLE device: connect, filter EMG data live, buffer, save CSV."""

    def __init__(self, ble_device, out_path, channels=None, role=None, position=None):
        self.ble_device = ble_device
        self.name = ble_device.name or "UNKNOWN"
        # Prefer the explicit channel count chosen/confirmed interactively
        # in select_devices() over guessing from the advertised name,
        # since the name has been observed to be wrong/misleading.
        self.channels = channels if channels is not None else channels_from_name(self.name)
        self.role = role or self.name
        # Which muscle/body position this physical device was worn at
        # (e.g. "brachioradialis", "flexor_carpi_ulnaris"), chosen
        # interactively in select_devices(). Falls back to the role name
        # so nothing breaks if position is ever omitted.
        self.position = position or self.role
        self.out_path = out_path
        self.client = None
        self.rows = []

        # Accelerometer (IMU) is OFF by default - a device only starts
        # collecting into accel_rows once start_accel_streaming() has been
        # called on it (see accel_calibrate.py / classify_local.py's
        # --accel flag). accel_rows holds (t, counter, ax, ay, az) tuples,
        # trimmed to the last ACCEL_BUFFER_MAXLEN samples so a long-running
        # session doesn't grow this unbounded.
        self.accel_streaming = False
        self.accel_rows = []

        # One filter pair PER CHANNEL — never share instances across channels
        self.notch_filters = []
        self.emg_filters = []
        for _ in range(self.channels):
            notch = NotchFilter()
            notch.set_sampling_rate(SAMPLING_RATE)
            self.notch_filters.append(notch)

            emg = EXGFilter()
            emg.set_bits(ADC_BITS, SAMPLING_RATE)
            self.emg_filters.append(emg)

    def handle_notify(self, _, data: bytearray):
        expected_len = SAMPLES_PER_PACKET * (1 + self.channels * 2)
        if len(data) != expected_len:
            # Ignore malformed/partial packets
            return

        offset = 0
        t = time.time()
        for _ in range(SAMPLES_PER_PACKET):
            counter = data[offset]
            filtered_vals = []
            for ch in range(self.channels):
                raw_val = (data[offset + 1 + ch * 2] << 8) | data[offset + 2 + ch * 2]

                notched = self.notch_filters[ch].process(raw_val, NOTCH_TYPE)
                filtered = self.emg_filters[ch].process(notched, EMG_TYPE)

                filtered_vals.append(filtered)
            offset += 1 + self.channels * 2
            self.rows.append([t, counter] + filtered_vals)

    def handle_imu_notify(self, _, data: bytearray):
        """Parses raw accel notifications - see IMU_SAMPLE_SIZE's comment
        above for the wire format. Unlike handle_notify() (EMG), a
        notification here can be a variable number of whole 7-byte
        records, so we just walk it in 7-byte strides instead of checking
        against one fixed expected_len; any leftover partial tail
        (shouldn't normally happen) is dropped rather than crashing."""
        n_samples = len(data) // IMU_SAMPLE_SIZE
        if n_samples == 0:
            return
        t = time.time()
        for i in range(n_samples):
            offset = i * IMU_SAMPLE_SIZE
            counter = data[offset]
            ax, ay, az = struct.unpack_from(">hhh", data, offset + 1)
            self.accel_rows.append((t, counter, ax, ay, az))
        if len(self.accel_rows) > ACCEL_BUFFER_MAXLEN:
            del self.accel_rows[: len(self.accel_rows) - ACCEL_BUFFER_MAXLEN]

    async def connect(self):
        """Just connect + subscribe. Must be called ONE DEVICE AT A TIME —
        BlueZ can't handle concurrent Connect() calls (raises
        org.bluez.Error.InProgress if you gather() these)."""
        self.client = BleakClient(self.ble_device.address)
        await self.client.connect()
        await self.client.start_notify(DATA_CHAR_UUID, self.handle_notify)

    async def start_accel_streaming(self):
        """Subscribe to this device's IMU characteristic. Independent of
        start_streaming()/START-STOP (those control the EMG data
        characteristic only) - the firmware's imuTask() streams accel
        continuously whenever `streaming` is true, i.e. as soon as EMG
        streaming has been started with start_streaming(). Safe to call
        even if this device was never intended to be the accel source;
        just don't call it and accel_rows simply stays empty."""
        if self.accel_streaming:
            return
        await self.client.start_notify(IMU_CHAR_UUID, self.handle_imu_notify)
        self.accel_streaming = True

    async def stop_accel_streaming(self):
        if not self.accel_streaming:
            return
        try:
            await self.client.stop_notify(IMU_CHAR_UUID)
        except Exception as e:
            print(f"  (warning) failed to stop accel notify for {self.name}: {e}")
        self.accel_streaming = False

    async def start_streaming(self):
        """Send START command. Safe to call concurrently once all devices
        are already connected."""
        await self.client.write_gatt_char(CONTROL_CHAR_UUID, b"STOP", response=True)
        await asyncio.sleep(0.1)
        await self.client.write_gatt_char(CONTROL_CHAR_UUID, b"START", response=True)

    async def stop_and_disconnect(self):
        if self.accel_streaming:
            await self.stop_accel_streaming()
        try:
            await self.client.write_gatt_char(CONTROL_CHAR_UUID, b"STOP", response=True)
            await self.client.stop_notify(DATA_CHAR_UUID)
        except Exception as e:
            print(f"  (warning) clean stop failed for {self.name}: {e}")
        try:
            await self.client.disconnect()
        except Exception:
            pass

    def save_csv(self):
        """Per-device raw dump — kept available for debugging, but normal
        recording now uses merge_and_save() below instead so training data
        is one combined multi-channel file per trial."""
        header = ["timestamp", "counter"] + [f"ch{i + 1}" for i in range(self.channels)]
        with open(self.out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(self.rows)
        print(f"  Saved {len(self.rows)} filtered samples -> {self.out_path}")


def upload_to_edge_impulse(rows, channel_headers, label, metadata=None, filename_hint="sample"):
    """Send ONE segment of merged, filtered channel data to Edge Impulse's
    ingestion API (https://docs.edgeimpulse.com/apis/ingestion) as a CSV
    sample.

    `rows` is a list of [timestamp_sec, ch1, ch2, ...] rows (packet-counter
    columns must already be stripped out by the caller - EI's CSV format
    wants ONLY the timestamp plus actual sensor channels, see
    https://docs.edgeimpulse.com/tools/specifications/data-acquisition/csv).

    The exported timestamp column is NOT derived from row[0] (the raw
    wall-clock time.time() each row was captured at). That raw value is
    unreliable for this purpose: handle_notify() stamps all
    SAMPLES_PER_PACKET (20) samples in one BLE packet with the SAME
    time.time() call, so the raw column contains long runs of identical
    values - which Edge Impulse's parser rejects with "Could not determine
    frequency, the timestamp column should contain increasing numbers"
    (this only reliably trips the parser on SHORT uploads - a handful of
    packets - which is exactly what per-rep live segments are; a 60s rest
    recording has enough total packets that EI's heuristic can usually
    paper over it, which is why rest appeared to work while short gesture
    reps failed).

    Since the true hardware sampling rate is already known (SAMPLING_RATE),
    there's no need to infer it from noisy capture times at all: this
    generates a clean synthetic timestamp at exactly that fixed interval
    (0, 2, 4, ... ms for 500Hz) instead, which is both strictly increasing
    and exactly correct.

    No-ops quietly (after one warning) if EI_UPLOAD_ENABLED is False, the
    'requests' package isn't installed, or no API key was provided.
    """
    if not EI_UPLOAD_ENABLED:
        return
    if requests is None:
        print("  (warning) --ei_upload was set but the 'requests' package isn't installed "
              "- run: pip install requests. Skipping upload.")
        return
    if not EI_API_KEY:
        print("  (warning) --ei_upload was set but no API key was given "
              "(--ei_api_key or the EI_API_KEY env var). Skipping upload.")
        return
    if not rows:
        return

    category = "testing" if random.random() < EI_TEST_SPLIT else "training"

    interval_ms = 1000.0 / SAMPLING_RATE
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp"] + channel_headers)
    for i, row in enumerate(rows):
        ts_ms = int(round(i * interval_ms))
        w.writerow([ts_ms] + list(row[1:]))
    csv_bytes = buf.getvalue().encode("utf-8")

    ts_tag = time.strftime("%Y%m%d-%H%M%S")
    fname = f"{filename_hint}_{ts_tag}.csv"

    headers = {"x-api-key": EI_API_KEY, "x-label": label}
    if metadata:
        # Edge Impulse requires every metadata VALUE to be a string - an
        # int (trial_num, segment index) or a dict (the positions map)
        # gets rejected with "Metadata is not valid: Value for metadata
        # key ... is not of type string". Stringify anything that isn't
        # already a plain str, rather than relying on every call site to
        # remember to do it themselves.
        safe_metadata = {
            k: (v if isinstance(v, str) else json.dumps(v))
            for k, v in metadata.items()
        }
        headers["x-metadata"] = json.dumps(safe_metadata)

    try:
        res = requests.post(
            url=f"{EI_INGESTION_URL}/api/{category}/files",
            headers=headers,
            files={"data": (fname, csv_bytes, "text/csv")},
            timeout=30,
        )
        # A 200 status and even a top-level "success":true don't prove the
        # sample actually got stored - EI wraps per-file results in a
        # "files" list, and each entry has its OWN success/error (this is
        # exactly how a metadata-type rejection showed up as an apparent
        # "success" before this fix: outer success=true, inner
        # files[0].success=false). Check the per-file result specifically.
        body_text = res.text.strip()
        parsed = None
        file_ok = None
        file_error = None
        sample_id = None
        try:
            parsed = res.json()
            files_result = parsed.get("files") or []
            if files_result:
                entry = files_result[0]
                file_ok = bool(entry.get("success"))
                file_error = entry.get("error")
                sample_id = entry.get("sampleId") or entry.get("id")
            else:
                file_ok = bool(parsed.get("success"))
        except Exception:
            pass  # non-JSON body - fall back to status code alone below

        succeeded = (res.status_code == 200) and (file_ok is not False)

        if succeeded:
            id_part = f", sampleId={sample_id}" if sample_id else ""
            print(f"  -> Edge Impulse: uploaded '{fname}' ({len(rows)} samples, "
                  f"category={category}, label='{label}'{id_part}).")
        else:
            err = file_error or body_text
            print(f"  (warning) Edge Impulse upload failed [{res.status_code}]: {err}")
    except Exception as e:
        print(f"  (warning) Edge Impulse upload error: {e}")


def channel_position_sort_key(r):
    """Sort key used everywhere channel column order matters: pins each
    recorder's position against CHANNEL_POSITION_ORDER so e.g.
    brachioradialis always sorts before flexor_carpi_ulnaris, regardless
    of dev1/dev2 selection order. Shared by merge_and_save() (final CSV
    column order) and record_gesture()'s live per-segment EI uploads, so
    both paths can never disagree about which channels are which."""
    norm = "".join(c for c in r.position if c.isalnum() or c in ("-", "_")).lower()
    try:
        return (0, CHANNEL_POSITION_ORDER.index(norm), "")
    except ValueError:
        # Unrecognized position: sort alphabetically, after every known
        # position, so it never silently jumps ahead of one that IS in
        # CHANNEL_POSITION_ORDER.
        return (1, 0, norm)


def channel_headers_for(recorders_sorted):
    """Build the ch{n}_{position} header list for an already
    position-sorted list of recorders - shared by the final merged CSV
    and by live per-segment EI uploads so column naming never drifts
    between the two paths."""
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
    if unknown_positions:
        print(f"  (warning) position(s) {unknown_positions} aren't in CHANNEL_POSITION_ORDER "
              f"{CHANNEL_POSITION_ORDER} - they're placed after the known positions and sorted "
              f"alphabetically among themselves. If this was meant to match an existing "
              f"position, check for a typo; otherwise add it to CHANNEL_POSITION_ORDER so its "
              f"column slot is pinned down explicitly too.")


def merge_and_save(gesture_dir, gesture_name, trial_num, recorders, reps=None, mode="reps", subject_name=None):
    """Merge every connected device's filtered samples into ONE csv, side by
    side, sample-index-aligned (dev1's channels first, then dev2's, ...).

    Why index-aligned rather than timestamp-aligned: both devices are told
    to START streaming concurrently (asyncio.gather in start_streaming, see
    record_gesture() below), so sample i of dev1 and sample i of dev2 were
    captured at essentially the same instant. This is what makes it valid
    to treat the two boards as one combined N-channel sensor (e.g. two
    3-channel boards worn on opposite sides of the same arm -> one
    6-channel gesture reading) instead of training two separate models.

    If the two streams end up with different sample counts (packet loss,
    BLE jitter), both are truncated to the shorter length so every row
    stays aligned across devices.

    If reps is given (a list of {"go": time.time(), "stop": time.time()|None}
    dicts, one per rep heard during the trial), a "<csv name>.beep.json"
    sidecar is written alongside the CSV recording every rep's go/stop
    sample index and the resulting list of clean "segments" (sample ranges)
    that are safe to train on:
      - mode="reps" (active gestures): each rep's segment starts
        REACTION_DELAY_SEC after its "go" beep and ends at its "stop" beep
        (the double, lower-pitched cue) - i.e. exactly the window the user
        was actually told to hold the gesture for. If a rep has no stop
        timestamp (trial was interrupted mid-hold), it falls back to that
        rep's own randomly-drawn hold_sec (see reps[i]["hold_sec"]) after
        "go", clipped so it never runs into the next rep's "go" cue.
      - mode="continuous" (rest): the single rep's "go" beep just marks
        "recording started for real"; everything from REACTION_DELAY_SEC
        after it to the end of the trial is one long valid segment.
    train_gesture_model.py only builds training windows from inside these
    segments, so reaction time and inter-rep relax time never get labeled
    as the gesture (or bleed into a neighboring rest recording).

    NOTE on Edge Impulse: this function no longer uploads anything itself.
    When --ei_upload is on, each segment is now streamed to Edge Impulse
    LIVE, the moment its stop-beep (or, for rest, the end of recording)
    fires - see _upload_segment_live() and its call sites in
    record_gesture() below. This function still computes and writes the
    exact same segments to the local beep.json sidecar, purely as the
    permanent local record of what was uploaded.

    Returns a dict with csv_path/beep_path/num_samples/num_segments/
    total_valid_samples/mode for the caller to register in the subject's
    dataset_index.json, or None if nothing was captured.
    """
    recorders_sorted = sorted(recorders, key=channel_position_sort_key)
    _warn_unknown_positions(recorders_sorted)

    lengths = [len(r.rows) for r in recorders_sorted]
    n = min(lengths) if lengths else 0

    if len(set(lengths)) > 1:
        print(f"  (warning) devices returned different sample counts {lengths} "
              f"- truncating all to the shortest ({n}) to keep channels aligned.")
    if n == 0:
        print("  (warning) no samples captured - nothing to save for this trial.")
        return None

    header = ["timestamp"] + [f"counter_{r.role}_{r.position}" for r in recorders_sorted]
    ch_num = 0
    for r in recorders_sorted:
        for _ in range(r.channels):
            ch_num += 1
            # Position is baked right into the column name (e.g.
            # "ch1_brachioradialis") so which band a channel came from is
            # readable straight off the header, independent of role/dev
            # order that run - it's a second, human-visible confirmation
            # on top of the position-based sort above.
            header.append(f"ch{ch_num}_{r.position}")

    rows = []
    for i in range(n):
        row = [recorders_sorted[0].rows[i][0]]          # reference timestamp
        row += [r.rows[i][1] for r in recorders_sorted]  # each device's packet counter
        for r in recorders_sorted:
            row.extend(r.rows[i][2:])                    # that device's filtered channels
        rows.append(row)

    addr_tag = "-".join(r.ble_device.address.replace(":", "")[-4:] for r in recorders_sorted)
    pos_tag = "-".join(
        ("".join(c for c in r.position if c.isalnum() or c in ("-", "_")).lower() or r.role)
        for r in recorders_sorted
    )
    ts_tag = time.strftime("%Y%m%d-%H%M%S")
    fname = f"{gesture_name}_trial{trial_num}_{ts_tag}_merged_{pos_tag}_{addr_tag}.csv"
    out_path = os.path.join(gesture_dir, fname)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    roles = "+".join(f"{r.role}[{r.position}]({r.channels}ch)" for r in recorders_sorted)
    print(f"  Saved {n} merged samples, {ch_num}ch total [{roles}] -> {out_path}")
    col_order = " | ".join(
        f"ch{start + 1}-{start + r.channels}={r.position}"
        for r, start in zip(
            recorders_sorted,
            [sum(rr.channels for rr in recorders_sorted[:i]) for i in range(len(recorders_sorted))],
        )
    )
    print(f"  Column order this trial: {col_order}")

    result = {
        "csv_path": out_path,
        "beep_path": None,
        "num_samples": n,
        "num_channels": ch_num,
        "mode": mode,
        "num_segments": 0,
        "total_valid_samples": None,
        "positions": {r.role: r.position for r in recorders_sorted},
    }

    if reps:
        timestamps = [row[0] for row in rows]

        def sample_index_for(ts):
            return next((i for i, s_ts in enumerate(timestamps) if s_ts >= ts), n)

        reaction_delay_samples = int(round(REACTION_DELAY_SEC * SAMPLING_RATE))

        rep_indices = []
        for rep in reps:
            go_idx = sample_index_for(rep["go"])
            stop_idx = sample_index_for(rep["stop"]) if rep.get("stop") is not None else None
            rep_indices.append({"go": go_idx, "stop": stop_idx})

        segments = []
        for rep_i, idx in enumerate(rep_indices):
            start = min(idx["go"] + reaction_delay_samples, n)
            if mode == "continuous":
                end = n  # rest: everything after the reaction delay is valid
            elif idx["stop"] is not None:
                end = min(idx["stop"], n)  # exact stop-cue timestamp, most precise
            else:
                # Trial was interrupted before the stop cue fired - fall back
                # to that specific rep's own randomly-drawn hold duration
                # (each rep gets a different one) rather than a fixed value.
                rep_hold_sec = reps[rep_i].get("hold_sec", GESTURE_HOLD_MAX_SEC)
                hold_samples = int(round(rep_hold_sec * SAMPLING_RATE))
                end = min(start + hold_samples, n)
            # Never let a segment bleed into the next rep's go cue.
            if rep_i + 1 < len(rep_indices):
                end = min(end, rep_indices[rep_i + 1]["go"])
            if end > start:
                segments.append([start, end])

        total_valid = sum(e - s for s, e in segments)
        beep_meta = {
            "mode": mode,
            "reps": [
                {
                    "go_time": rep["go"],
                    "stop_time": rep.get("stop"),
                    "hold_sec": rep.get("hold_sec") if mode == "reps" else None,
                }
                for rep in reps
            ],
            "rep_sample_indices": rep_indices,
            "reaction_delay_sec": REACTION_DELAY_SEC,
            "gesture_hold_range_sec": (
                [GESTURE_HOLD_MIN_SEC, GESTURE_HOLD_MAX_SEC] if mode == "reps" else None
            ),
            "segments": segments,
            "total_samples": n,
        }
        beep_path = out_path[:-4] + ".beep.json" if out_path.endswith(".csv") else out_path + ".beep.json"
        with open(beep_path, "w") as bf:
            json.dump(beep_meta, bf, indent=2)

        print(f"  {len(rep_indices)} rep(s) -> {len(segments)} usable "
              f"segment(s), {total_valid} clean samples total "
              f"({total_valid / SAMPLING_RATE:.2f}s) -> {beep_path}")
        if not segments:
            print(f"  (warning) no usable segments in this trial - reps may have "
                  f"been too close together or the trial stopped too early. "
                  f"Consider recording it again.")

        result["beep_path"] = beep_path
        result["num_segments"] = len(segments)
        result["total_valid_samples"] = total_valid

        # Edge Impulse upload no longer happens here - it happens LIVE,
        # segment by segment, right as each stop-beep (or end-of-recording
        # for rest) fires, inside record_gesture(). See
        # _upload_segment_live() below. This just confirms locally that
        # the segments this function computed match what should already
        # have been sent.
        if EI_UPLOAD_ENABLED:
            print(f"  (Edge Impulse: {len(segments)} segment(s) were streamed live during "
                  f"recording, not uploaded again here.)")

    return result


async def discover_devices(timeout=6):
    print(f"Scanning for {DEVICE_NAME_PREFIX}* devices ({timeout}s)...")
    devices = await BleakScanner.discover(timeout=timeout)
    found = [d for d in devices if d.name and d.name.startswith(DEVICE_NAME_PREFIX)]
    if not found:
        raise RuntimeError(
            f"No {DEVICE_NAME_PREFIX}* devices found. Make sure both are powered on and advertising."
        )
    return found


def next_trial_number(subject_dir, gesture_name):
    """Look at what's already saved on disk for this subject+gesture and
    return the next trial number to use, so re-running the script (a new
    process, with a fresh in-memory trial_counters dict) continues
    numbering from where the LAST session left off instead of starting
    back at 1 and overwriting existing files."""
    gesture_dir = os.path.join(subject_dir, gesture_name)
    existing = glob.glob(os.path.join(gesture_dir, f"{gesture_name}_trial*_merged_*.csv"))
    max_trial = 0
    for path in existing:
        fname = os.path.basename(path)
        # fname looks like: {gesture_name}_trial{N}_{timestamp}_merged_{addrs}.csv
        try:
            after_trial = fname.split("_trial", 1)[1]
            num_str = after_trial.split("_", 1)[0]
            max_trial = max(max_trial, int(num_str))
        except (IndexError, ValueError):
            continue
    return max_trial + 1


# ==============================
# Central dataset index
# ==============================
# ONE "dataset_index.json" lives directly under training_data/ (OUTPUT_ROOT)
# and tracks every subject/gesture/session in the whole dataset:
#   {"subjects": {subject_name: {gesture_name: {"sessions": [ {...} ]}}}}
# It's the single place that answers "how much data do I have, for which
# subjects and gestures, and which of those recording sessions should
# actually be used for training" - train_gesture_model.py reads the
# "include_in_training" flag on each session and skips any session set to
# false (e.g. a trial where the user noticed halfway through that their
# electrode had slipped, but doesn't want to delete the raw CSV) -
# entirely automatically, no prompting.
DATASET_INDEX_FILENAME = "dataset_index.json"


def dataset_index_path(output_root):
    return os.path.join(output_root, DATASET_INDEX_FILENAME)


def load_dataset_index(output_root):
    """Load the single central dataset_index.json, or return a fresh empty
    one if it doesn't exist yet (first recording ever)."""
    path = dataset_index_path(output_root)
    if os.path.exists(path):
        with open(path) as f:
            index = json.load(f)
        index.setdefault("subjects", {})
        return index
    return {"subjects": {}}


def save_dataset_index(output_root, index):
    path = dataset_index_path(output_root)
    with open(path, "w") as f:
        json.dump(index, f, indent=2)
    return path


def register_session(index, subject_name, gesture_name, session_result, trial_num):
    """Add (or overwrite, if re-running the same trial number) one
    recording session's stats into the in-memory central index. Every new
    session defaults to include_in_training=True - use the 'sessions'
    command in main() to flip individual sessions to False without
    deleting them."""
    if session_result is None:
        return
    subjects = index.setdefault("subjects", {})
    gestures = subjects.setdefault(subject_name, {})
    entry = gestures.setdefault(gesture_name, {"sessions": []})
    sessions = entry["sessions"]

    session_record = {
        "trial": trial_num,
        "csv": os.path.basename(session_result["csv_path"]),
        "beep_json": (
            os.path.basename(session_result["beep_path"])
            if session_result.get("beep_path") else None
        ),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": session_result["mode"],
        "num_samples": session_result["num_samples"],
        "num_channels": session_result["num_channels"],
        "num_segments": session_result["num_segments"],
        "total_valid_samples": session_result["total_valid_samples"],
        "positions": session_result.get("positions"),
        "include_in_training": True,
    }

    # Overwrite an existing entry for the same trial number rather than
    # duplicating it (shouldn't normally happen since trial numbers are
    # monotonically re-derived from disk, but keeps re-runs idempotent).
    for i, existing in enumerate(sessions):
        if existing.get("trial") == trial_num:
            session_record["include_in_training"] = existing.get("include_in_training", True)
            sessions[i] = session_record
            return
    sessions.append(session_record)


def print_dataset_summary(index, subject_name=None):
    """Print a per-gesture table: how many sessions exist, how many are
    marked for training, and how many clean (post-beep-trim) samples are
    available in total. Scoped to one subject if given, otherwise every
    subject in the central index."""
    subjects = index.get("subjects", {})
    names = [subject_name] if subject_name else sorted(subjects)
    if not any(subjects.get(n) for n in names):
        print("  (no recordings yet)")
        return
    for name in names:
        gestures = subjects.get(name, {})
        if not gestures:
            continue
        print(f"  subject '{name}':")
        print(f"    {'gesture':<16} {'sessions':>9} {'included':>9} {'valid samples':>15}")
        for gesture_name in sorted(gestures):
            sessions = gestures[gesture_name]["sessions"]
            included = [s for s in sessions if s.get("include_in_training", True)]
            valid_total = sum(
                s.get("total_valid_samples") or s.get("num_samples") or 0 for s in included
            )
            print(f"    {gesture_name:<16} {len(sessions):>9} {len(included):>9} {valid_total:>15}")


def sessions_menu(output_root, index):
    """Interactive loop for reviewing every subject/gesture/session in the
    central index and toggling which ones are used for training. Doesn't
    touch the CSV files on disk - only the include_in_training flag in
    dataset_index.json, so nothing is ever deleted and a session can be
    flipped back on later."""
    while True:
        subjects = index.get("subjects", {})
        if not subjects:
            print("  (nothing recorded yet)")
            return
        print("\n--- All recorded sessions ---")
        for subject_name in sorted(subjects):
            gestures = subjects[subject_name]
            for gesture_name in sorted(gestures):
                sessions = sorted(gestures[gesture_name]["sessions"], key=lambda s: s["trial"])
                print(f"\n  {subject_name} / {gesture_name}:")
                for s in sessions:
                    flag = "TRUE " if s.get("include_in_training", True) else "false"
                    valid = s.get("total_valid_samples")
                    valid_str = f"{valid} valid samples" if valid is not None else f"{s['num_samples']} samples"
                    print(f"    [{flag}] trial {s['trial']:>3}  {s.get('mode', '?'):<10} "
                          f"{valid_str:<22} {s['csv']}")
        print(
            "\n  Commands: 'toggle <subject> <gesture> <trial>' flips include_in_training, "
            "'done' returns to the main menu."
        )
        cmd = input("  > ").strip()
        if not cmd or cmd.lower() in ("done", "q", "quit", "exit"):
            return
        parts = cmd.split()
        if len(parts) == 4 and parts[0].lower() == "toggle":
            _, subj, g, t = parts
            try:
                trial_num = int(t)
            except ValueError:
                print("  Trial number must be an integer.")
                continue
            sessions = subjects.get(subj, {}).get(g, {}).get("sessions", [])
            match = next((s for s in sessions if s["trial"] == trial_num), None)
            if match is None:
                print(f"  No session found for '{subj}' / '{g}' trial {trial_num}.")
                continue
            match["include_in_training"] = not match.get("include_in_training", True)
            save_dataset_index(output_root, index)
            state = "included in" if match["include_in_training"] else "excluded from"
            print(f"  trial {trial_num} of '{subj}/{g}' is now {state} training.")
        else:
            print("  Didn't understand that. Try: toggle alice fist 2")


def _device_roles_cache_path(output_root):
    return os.path.join(output_root, DEVICE_ROLES_CACHE_FILENAME)


def _load_device_roles_cache(output_root):
    """Return {mac_address: {"role": ..., "channels": ...}} remembered from
    a previous run, or {} if there isn't one yet. Purely a convenience so
    you're not forced to re-pick the same two boards every single run -
    it's never required and select_devices() always lets you change it."""
    path = _device_roles_cache_path(output_root)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_device_roles_cache(output_root, roles_by_addr):
    try:
        with open(_device_roles_cache_path(output_root), "w") as f:
            json.dump(roles_by_addr, f, indent=2)
    except OSError:
        pass


def _prompt_position(role, d):
    """Ask the user which muscle/body position this physical device is
    worn at (e.g. brachioradialis vs flexor carpi ulnaris). Purely a
    label - it has no effect on BLE parsing - but it gets stamped into
    the merged CSV's filename, the dataset index, and (if enabled) the
    Edge Impulse metadata, so you can always tell which physical channel
    block came from which spot on the arm."""
    print(f"\n  Position for {role} [{d.name} - {d.address}]:")
    for i, p in enumerate(COMMON_POSITIONS):
        print(f"    [{i}] {p}")
    ans = input("  Choose a number, or type a custom position name: ").strip()
    if not ans:
        return role  # no label given - fall back to the role name
    if ans.isdigit() and 0 <= int(ans) < len(COMMON_POSITIONS):
        choice = COMMON_POSITIONS[int(ans)]
        if choice.startswith("other"):
            custom = input("    Enter custom position name: ").strip()
            return custom or role
        return choice
    return ans  # treat free text as a custom position name


def select_devices(found, output_root=OUTPUT_ROOT):
    """Let the user pick which discovered device(s) to connect to, in
    which dev1/dev2/... order, and which muscle/body POSITION each one is
    worn at (e.g. brachioradialis vs flexor carpi ulnaris), instead of
    relying on a hardcoded MAC-address table. Returns a list of
    (device, role, channels, position) in the chosen order.

    BleakScanner.discover() order is NOT stable across runs, so devices are
    listed with a stable sort (by address) and the user's picks - not scan
    order - determine dev1 vs dev2. Picks (role, channels, AND position)
    are cached by MAC address in training_data/.device_roles_cache.json so
    re-running the script can offer last time's choice as a one-key
    default; you can always pick differently.
    """
    found = sorted(found, key=lambda d: d.address)
    cache = _load_device_roles_cache(output_root)

    print("\nDiscovered devices:")
    for i, d in enumerate(found):
        cached = cache.get(d.address.upper())
        hint = (
            f"  (last used as {cached['role']}, {cached['channels']}ch, "
            f"position={cached.get('position', cached['role'])})"
        ) if cached else ""
        print(f"  [{i}] {d.name} - {d.address}{hint}")

    # Offer to reuse last session's picks in one step, if every cached
    # device is still present in this scan.
    if cache and all(
        any(d.address.upper() == addr for d in found) for addr in cache
    ):
        ans = input(
            "\nUse the same device roles and positions as last time? [Y/n]: "
        ).strip().lower()
        if ans in ("", "y", "yes"):
            resolved = [
                (
                    d,
                    cache[d.address.upper()]["role"],
                    cache[d.address.upper()]["channels"],
                    cache[d.address.upper()].get("position", cache[d.address.upper()]["role"]),
                )
                for d in found
                if d.address.upper() in cache
            ]
            resolved.sort(key=lambda t: t[1])
            return resolved

    print(
        "\nPick which device(s) to connect to and record from. Enter their "
        "index numbers in order (dev1 first, then dev2, ...), e.g. '0,1'."
    )
    while True:
        raw = input("  Devices to use: ").strip()
        try:
            indices = [int(tok) for tok in raw.replace(",", " ").split()]
        except ValueError:
            print("  Please enter index numbers only, e.g. '0,1'.")
            continue
        if not indices:
            print("  Pick at least one device.")
            continue
        if len(set(indices)) != len(indices):
            print("  Each device can only be picked once.")
            continue
        if any(i < 0 or i >= len(found) for i in indices):
            print(f"  Index out of range - choose between 0 and {len(found) - 1}.")
            continue
        break

    resolved = []
    new_cache = {}
    for role_num, i in enumerate(indices, start=1):
        d = found[i]
        role = f"dev{role_num}"
        guessed = channels_from_name(d.name or "")
        ans = input(
            f"  Channels for {role} [{d.name} - {d.address}] "
            f"(guessed {guessed}ch, press Enter to accept or type a number): "
        ).strip()
        if ans:
            try:
                channels = int(ans)
            except ValueError:
                print(f"  Couldn't parse '{ans}', using guessed {guessed}ch.")
                channels = guessed
        else:
            channels = guessed
        position = _prompt_position(role, d)
        resolved.append((d, role, channels, position))
        new_cache[d.address.upper()] = {"role": role, "channels": channels, "position": position}

    _save_device_roles_cache(output_root, new_cache)
    return resolved


async def _upload_segment_live(loop, recorders_sorted, gesture_name, trial_num, seg_i,
                                go_time, stop_time, subject_name):
    """Slice out ONE clean go->stop segment from each device's buffered
    rows RIGHT NOW and upload it to Edge Impulse immediately - this is
    what makes the upload "live": each rep is sent the moment its
    stop-beep fires (or, for rest, the moment recording actually ends),
    instead of waiting for the whole trial to finish.

    Mirrors the exact same reaction-delay trimming and start/end math as
    merge_and_save()'s segment computation, just evaluated against
    whatever's in the recorders' buffers at this instant rather than the
    full, final, length-truncated trial. Runs the blocking network call in
    a thread executor so it never stalls the beep-timing loop that's
    scheduling it. No-ops quietly if EI_UPLOAD_ENABLED is False.
    """
    if not EI_UPLOAD_ENABLED:
        return

    # Never index past what the SLOWEST device has actually delivered so
    # far - a device that's a little behind on BLE packets at this exact
    # instant just means this segment's tail gets caught by the next
    # trial's buffer state; safer than crashing on an index it doesn't
    # have yet.
    avail = min(len(r.rows) for r in recorders_sorted)
    if avail == 0:
        return

    timestamps = [recorders_sorted[0].rows[i][0] for i in range(avail)]

    def sample_index_for(ts):
        return next((i for i, s_ts in enumerate(timestamps) if s_ts >= ts), avail)

    reaction_delay_samples = int(round(REACTION_DELAY_SEC * SAMPLING_RATE))
    go_idx = sample_index_for(go_time)
    start = min(go_idx + reaction_delay_samples, avail)
    stop_idx = sample_index_for(stop_time)
    end = min(stop_idx, avail)

    if end <= start:
        print(f"  (warning) live segment #{seg_i} for '{gesture_name}' trial {trial_num} "
              f"came out empty (start={start}, end={end}) - skipping upload for this rep.")
        return

    rows = []
    for i in range(start, end):
        row = [recorders_sorted[0].rows[i][0]]
        for r in recorders_sorted:
            row.extend(r.rows[i][2:])
        rows.append(row)

    ch_headers = channel_headers_for(recorders_sorted)

    await loop.run_in_executor(
        None,
        upload_to_edge_impulse,
        rows,
        ch_headers,
        gesture_name,
        {
            "subject": subject_name,
            "gesture": gesture_name,
            "trial": trial_num,
            "segment": seg_i,
            "positions": {r.role: r.position for r in recorders_sorted},
        },
        f"{subject_name or 'subject'}_{gesture_name}_trial{trial_num}_seg{seg_i}",
    )


async def record_gesture(gesture_name, resolved_devices, trial_num, subject_dir):
    gesture_dir = os.path.join(subject_dir, gesture_name)
    os.makedirs(gesture_dir, exist_ok=True)

    recorders = []
    for dev, role, channels, position in resolved_devices:
        # No individual out_path needed anymore — merge_and_save() below
        # writes ONE combined file per trial instead of one per device.
        recorders.append(DeviceRecorder(dev, out_path=None, channels=channels, role=role, position=position))

    # Position-sorted once up front so the live EI uploads and the final
    # merge_and_save() column order always agree - see
    # channel_position_sort_key()'s docstring.
    recorders_sorted = sorted(recorders, key=channel_position_sort_key)
    _warn_unknown_positions(recorders_sorted)

    subject_name = os.path.basename(os.path.normpath(subject_dir))
    pending_uploads = []  # asyncio Tasks for in-flight live EI uploads this trial

    print(f"\nConnecting to {len(recorders)} device(s) for gesture '{gesture_name}' (trial {trial_num})...")
    fixed_order = " -> ".join(f"{r.role}[{r.position}]" for r in recorders)
    print(f"  Connect order (as selected at startup): {fixed_order}")
    # Connect ONE AT A TIME — BlueZ errors out (InProgress) on concurrent Connect() calls
    for r in recorders:
        print(f"  Connecting to {r.role} [{r.name}] position={r.position} "
              f"({r.ble_device.address}, {r.channels}ch)...")
        await r.connect()
    print("  All devices connected.")

    # Starting the stream (writing START) IS safe to do concurrently
    await asyncio.gather(*(r.start_streaming() for r in recorders))

    loop = asyncio.get_event_loop()
    is_rest = (gesture_name == REST_LABEL)

    if is_rest:
        # --- Simple flow: one beep, then hold the pose (relaxed/still) for
        # the whole rest of the trial. No reps needed since nothing is
        # supposed to change during a rest recording.
        print(f"\nGet ready for '{gesture_name}' (keep it relaxed/still)...")
        for i in range(int(BEEP_COUNTDOWN_SEC), 0, -1):
            print(f"  {i}...")
            await asyncio.sleep(1.0)
        print("  BEEP - go!")
        await loop.run_in_executor(None, play_go_cue)
        reps = [{"go": time.time(), "stop": None}]

        print(
            f"Recording (filtered)... stay relaxed. Press Enter to stop early, "
            f"or it will auto-stop after {MAX_RECORD_SECONDS}s."
        )
        input_task = loop.run_in_executor(None, input)
        timeout_task = asyncio.ensure_future(asyncio.sleep(MAX_RECORD_SECONDS))
        done, pending = await asyncio.wait(
            {input_task, timeout_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if timeout_task in done:
            print(f"\nReached {MAX_RECORD_SECONDS}s limit — stopping automatically.")
            # input_task can't be cancelled cleanly (it's blocking in a background
            # thread waiting on stdin) — it'll just resolve harmlessly whenever the
            # user eventually hits Enter at some later prompt.
        else:
            print("Enter pressed — stopping early.")
            timeout_task.cancel()

        # Rest has no "stop" beep by design - the moment recording actually
        # ends IS the segment's end. Fire the live upload for this one long
        # continuous segment right here.
        reps[0]["stop"] = time.time()
        if EI_UPLOAD_ENABLED:
            pending_uploads.append(asyncio.ensure_future(_upload_segment_live(
                loop, recorders_sorted, gesture_name, trial_num, 0,
                reps[0]["go"], reps[0]["stop"], subject_name,
            )))

    else:
        # --- Repeated-beep-reps flow: many short reps inside one recording
        # instead of one long hold. Each rep is: relax -> single high GO
        # beep ("do it now") -> hold for a random GESTURE_HOLD_MIN_SEC..MAX_SEC -> double low STOP
        # beep ("stop/relax now") -> repeat. This repeats roughly every
        # REP_INTERVAL_SEC (~20 reps over MAX_RECORD_SECONDS by default).
        # Every rep's go/stop timestamps get saved, and only the window
        # between them (skipping a bit of reaction time right after go) is
        # kept for training (see merge_and_save()); everything else -
        # reaction time and inter-rep relax time - is discarded. If
        # --ei_upload is on, that same clean window is also streamed to
        # Edge Impulse the instant the stop-beep fires, in the background.
        avg_hold_sec = (GESTURE_HOLD_MIN_SEC + GESTURE_HOLD_MAX_SEC) / 2
        expected_reps = max(1, round(MAX_RECORD_SECONDS / (REP_INTERVAL_SEC + avg_hold_sec)))
        print(
            f"\nRecording '{gesture_name}' - about {expected_reps} reps over up to "
            f"{MAX_RECORD_SECONDS}s. Each rep: a SINGLE beep means start the "
            f"gesture now, a DOUBLE beep (lower pitch) a RANDOM "
            f"{GESTURE_HOLD_MIN_SEC:.1f}-{GESTURE_HOLD_MAX_SEC:.1f}s later means stop "
            f"and relax until the next single beep - don't try to count/anticipate "
            f"it, just listen for the double beep. Press Enter at any time to stop early."
        )
        print("Get ready...")
        for i in range(int(BEEP_COUNTDOWN_SEC), 0, -1):
            print(f"  {i}...")
            await asyncio.sleep(1.0)

        reps = []
        stop_event = asyncio.Event()
        # Relax gap between "stop" and the next "go" - the hold duration is
        # now random per-rep (not a fixed value), so there's nothing fixed
        # to subtract here; REP_INTERVAL_SEC is just the relax time itself.
        relax_gap = max(0.3, REP_INTERVAL_SEC)

        async def beep_loop():
            while not stop_event.is_set():
                # Relax time before the next "go" cue.
                relax_wait = max(
                    0.3, relax_gap + random.uniform(-REP_INTERVAL_JITTER_SEC, REP_INTERVAL_JITTER_SEC)
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=relax_wait)
                    break  # stop requested during the relax wait
                except asyncio.TimeoutError:
                    pass
                if stop_event.is_set():
                    break

                # Single high beep: start the gesture now.
                await loop.run_in_executor(None, play_go_cue)
                # Draw a fresh random hold duration for THIS rep only, so the
                # gap before the stop cue can't be anticipated/counted.
                hold_sec = random.uniform(GESTURE_HOLD_MIN_SEC, GESTURE_HOLD_MAX_SEC)
                rep = {"go": time.time(), "stop": None, "hold_sec": hold_sec}
                reps.append(rep)
                # Deliberately not printing hold_sec here - showing it live
                # would let the user count/anticipate the stop beep instead
                # of actually reacting to it. It's still saved in the sidecar.
                print(f"  rep #{len(reps)} - GO (single beep)")

                # Hold window - wait for it, but bail early if stopped mid-hold.
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=hold_sec)
                    break  # stopped mid-hold; leave rep["stop"] as None
                except asyncio.TimeoutError:
                    pass

                # Double low beep: stop and relax now.
                await loop.run_in_executor(None, play_stop_cue)
                rep["stop"] = time.time()
                print(f"  rep #{len(reps)} - STOP (double beep, relax)")

                # Fire the live upload for this rep's clean segment right
                # now, as a background task - NOT awaited here, so it can't
                # delay the next rep's timing. Collected in pending_uploads
                # so record_gesture() can wait for all of them to finish
                # before this trial is considered done.
                if EI_UPLOAD_ENABLED:
                    seg_i = len(reps) - 1
                    pending_uploads.append(asyncio.ensure_future(_upload_segment_live(
                        loop, recorders_sorted, gesture_name, trial_num, seg_i,
                        rep["go"], rep["stop"], subject_name,
                    )))

        beeper_task = asyncio.ensure_future(beep_loop())

        input_task = loop.run_in_executor(None, input)
        timeout_task = asyncio.ensure_future(asyncio.sleep(MAX_RECORD_SECONDS))
        done, pending = await asyncio.wait(
            {input_task, timeout_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if timeout_task in done:
            print(f"\nReached {MAX_RECORD_SECONDS}s limit — stopping automatically.")
        else:
            print("Enter pressed — stopping early.")
            timeout_task.cancel()

        stop_event.set()
        await beeper_task
        completed = sum(1 for r in reps if r["stop"] is not None)
        print(f"  Recorded {len(reps)} rep(s) this trial ({completed} completed, "
              f"{len(reps) - completed} cut short).")

    await asyncio.gather(*(r.stop_and_disconnect() for r in recorders))

    if pending_uploads:
        print(f"  Waiting for {len(pending_uploads)} live Edge Impulse upload(s) to finish...")
        await asyncio.gather(*pending_uploads, return_exceptions=True)

    return merge_and_save(
        gesture_dir, gesture_name, trial_num, recorders,
        reps=reps, mode="continuous" if is_rest else "reps",
        subject_name=subject_name,
    )


async def main():
    found = await discover_devices()
    print("\nFound devices:")
    for i, d in enumerate(found):
        print(f"  [{i}] {d.name} - {d.address}")

    devices = select_devices(found)
    print("\nSelected device roles:")
    for d, role, channels, position in devices:
        print(f"  {role} ({position}): {d.name} - {d.address} ({channels}ch)")

    if len(devices) < 2:
        print(
            "\n(warning) Only found 1 device. You can still continue with just this one,"
            " or re-run once the second device is advertising."
        )

    # --- Subject identity ---
    # Everything below is scoped to ONE subject's folder (training_data/
    # <subject>/...), so different people's trials never mix in the same
    # gesture folder and each subject gets their own dataset_index.json.
    while True:
        subject_name = input(
            "\nEnter subject name (used as the folder name for this person's "
            "data): "
        ).strip()
        subject_name = "".join(c for c in subject_name if c.isalnum() or c in ("-", "_")).lower()
        if subject_name:
            break
        print("Invalid/empty subject name, try again.")

    subject_dir = os.path.join(OUTPUT_ROOT, subject_name)
    os.makedirs(subject_dir, exist_ok=True)
    index = load_dataset_index(OUTPUT_ROOT)
    save_dataset_index(OUTPUT_ROOT, index)  # create the central file on first run

    print(f"\nSubject: '{subject_name}' -> {subject_dir}/")
    print("Existing data for this subject:")
    print_dataset_summary(index, subject_name)

    # --- Always offer to record 'rest' (no-movement) baseline first ---
    # Without this class the model has to force every window into one of the
    # active gestures even when the hand is just sitting still. Doing it here,
    # up front, means you don't have to remember to type "rest" manually later.
    existing_rest_trials = next_trial_number(subject_dir, REST_LABEL) - 1
    if existing_rest_trials:
        print(f"\nFound {existing_rest_trials} existing '{REST_LABEL}' trial(s) already recorded for this subject.")
    ans = input(
        f"\nRecord '{REST_LABEL}' baseline trials now? Keep your hand relaxed/still "
        f"while recording. [Y/n]: "
    ).strip().lower()
    if ans in ("", "y", "yes"):
        try:
            n_trials = int(input("  How many rest trials? [default 3]: ").strip() or "3")
        except ValueError:
            n_trials = 3
        for i in range(n_trials):
            trial_num = next_trial_number(subject_dir, REST_LABEL)  # re-checked disk each time, never resets
            print(f"\n--- Rest trial {trial_num} ({i + 1} of {n_trials} this session) ---")
            try:
                session_result = await record_gesture(REST_LABEL, devices, trial_num, subject_dir)
                register_session(index, subject_name, REST_LABEL, session_result, trial_num)
                save_dataset_index(OUTPUT_ROOT, index)
            except Exception as e:
                print(f"Error during rest recording: {e}")

    while True:
        gesture_name = input(
            "\nEnter gesture name (e.g. fist, pinch, flexion, extension), "
            "'sessions' to review/toggle which recordings are used for "
            "training, or 'q' to quit: "
        ).strip()
        if gesture_name.lower() == "q":
            break
        if not gesture_name:
            continue
        if gesture_name.lower() == "sessions":
            sessions_menu(OUTPUT_ROOT, index)
            continue

        # sanitize folder-unsafe characters
        gesture_name = "".join(c for c in gesture_name if c.isalnum() or c in ("-", "_")).lower()
        if not gesture_name:
            print("Invalid gesture name, try again.")
            continue

        trial_num = next_trial_number(subject_dir, gesture_name)  # continues from whatever's already on disk

        try:
            session_result = await record_gesture(gesture_name, devices, trial_num, subject_dir)
            register_session(index, subject_name, gesture_name, session_result, trial_num)
            save_dataset_index(OUTPUT_ROOT, index)
        except Exception as e:
            print(f"Error during recording: {e}")

    print(f"\nDone. Subject '{subject_name}'s filtered dataset is in "
          f"'{subject_dir}', one subfolder per gesture. Final tally:")
    print_dataset_summary(index, subject_name)
    print(f"\nTo use only a subset of sessions when training, re-run this "
          f"script and pick 'sessions' from the menu, or hand-edit "
          f"'{dataset_index_path(OUTPUT_ROOT)}' directly.")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Record EMG gesture trials with a repeating beep cue."
    )
    ap.add_argument("--rep_interval", type=float, default=REP_INTERVAL_SEC,
                     help=f"average seconds between beeps during a gesture recording "
                          f"(default {REP_INTERVAL_SEC}) - raise this if the pace feels "
                          f"too fast to react to")
    ap.add_argument("--rep_interval_jitter", type=float, default=REP_INTERVAL_JITTER_SEC,
                     help=f"+/- random jitter on rep_interval (default {REP_INTERVAL_JITTER_SEC})")
    ap.add_argument("--gesture_hold_min", type=float, default=GESTURE_HOLD_MIN_SEC,
                     help=f"shortest possible random hold duration after each go beep, "
                          f"in seconds (default {GESTURE_HOLD_MIN_SEC})")
    ap.add_argument("--gesture_hold_max", type=float, default=GESTURE_HOLD_MAX_SEC,
                     help=f"longest possible random hold duration after each go beep, "
                          f"in seconds (default {GESTURE_HOLD_MAX_SEC})")
    ap.add_argument("--reaction_delay", type=float, default=REACTION_DELAY_SEC,
                     help=f"seconds right after each beep to discard as reaction time "
                          f"(default {REACTION_DELAY_SEC})")
    ap.add_argument("--max_record_seconds", type=int, default=MAX_RECORD_SECONDS,
                     help=f"hard cap per trial in seconds (default {MAX_RECORD_SECONDS})")
    ap.add_argument("--ei_upload", action="store_true",
                     help="also stream each clean segment to Edge Impulse via the ingestion API "
                          "(needs --ei_api_key or the EI_API_KEY env var)")
    ap.add_argument("--ei_api_key", type=str, default=None,
                     help="Edge Impulse project ingestion API key (starts with 'ei_'). "
                          "Overrides the EI_API_KEY env var if given.")
    ap.add_argument("--ei_test_split", type=float, default=EI_TEST_SPLIT,
                     help=f"fraction (0.0-1.0) of segments randomly sent to the 'testing' "
                          f"category instead of 'training' (default {EI_TEST_SPLIT})")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Override the module-level pacing constants from the CLI. Every
    # function above reads these by name at call time, so reassigning them
    # here (before main() actually runs) takes effect everywhere.
    REP_INTERVAL_SEC = args.rep_interval
    REP_INTERVAL_JITTER_SEC = args.rep_interval_jitter
    GESTURE_HOLD_MIN_SEC = args.gesture_hold_min
    GESTURE_HOLD_MAX_SEC = args.gesture_hold_max
    if GESTURE_HOLD_MIN_SEC > GESTURE_HOLD_MAX_SEC:
        print(
            f"Error: --gesture_hold_min ({GESTURE_HOLD_MIN_SEC}) can't be greater than "
            f"--gesture_hold_max ({GESTURE_HOLD_MAX_SEC})."
        )
        sys.exit(1)
    REACTION_DELAY_SEC = args.reaction_delay
    MAX_RECORD_SECONDS = args.max_record_seconds

    EI_UPLOAD_ENABLED = args.ei_upload
    if args.ei_api_key:
        EI_API_KEY = args.ei_api_key
    EI_TEST_SPLIT = args.ei_test_split
    if EI_UPLOAD_ENABLED:
        if not EI_API_KEY:
            print(
                "Error: --ei_upload was set but no API key was given. Pass "
                "--ei_api_key ei_xxxx or set the EI_API_KEY environment variable."
            )
            sys.exit(1)
        print(f"Edge Impulse upload: ON (test split={EI_TEST_SPLIT:.0%})")

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Error: {e}")