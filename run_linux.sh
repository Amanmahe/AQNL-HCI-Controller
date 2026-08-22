#!/usr/bin/env bash
# Gesture Control Lab - one-click setup and launch for Linux (including
# the Arduino Uno Q's Debian-based Linux side).
#
# How to run this the first time:
#   Right-click this file in your file manager and choose "Run in
#   Terminal" (or "Allow executing as program" first if that option is
#   greyed out), OR open a terminal in this folder and run:
#       chmod +x run_linux.sh
#       ./run_linux.sh
# Every time after that, double-clicking it (or re-running ./run_linux.sh)
# is enough - it only re-installs things that are actually missing.
#
# This always sets up (and reuses) a Python virtual environment in a
# folder called "env" right next to this script - the SAME one described
# in the README's manual setup instructions. That matters if you ever
# want to run another script from this repo (like neurostrike.py) in a
# separate terminal alongside the GUI: open a new terminal, `cd` into
# this folder, run `source env/bin/activate`, and you're in the exact
# same environment this script just set up - no second setup needed.

set -e
cd "$(dirname "$0")"

echo "============================================"
echo "  Gesture Control Lab - Setup and Launch"
echo "============================================"
echo
echo "This will check that Python and its GUI toolkit are installed,"
echo "install anything else this app needs, and then start the app."
echo "You do not need to do anything else."
echo

# ================================================================
# Step 1: find python3.
# ================================================================
PYTHON_CMD=""
if command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
fi

if [ -z "$PYTHON_CMD" ]; then
    echo "[Python not found] Trying to install it automatically..."
    if command -v apt >/dev/null 2>&1; then
        sudo apt update
        sudo apt install -y python3 python3-pip python3-tk python3-venv
        PYTHON_CMD="python3"
    else
        echo "Could not find 'apt' on this system, so Python can't be"
        echo "installed automatically. Please install Python 3 for your"
        echo "Linux distribution, then run this script again."
        read -r -p "Press Enter to close..."
        exit 1
    fi
fi

echo "Found Python:"
$PYTHON_CMD --version
echo

# ================================================================
# Step 2: make sure tkinter (the GUI toolkit) is available. On
# Debian/Ubuntu (including the Uno Q) this is a separate OS package,
# not something pip can install.
# ================================================================
if ! $PYTHON_CMD -c "import tkinter" >/dev/null 2>&1; then
    echo "Installing the GUI toolkit (python3-tk)..."
    if command -v apt >/dev/null 2>&1; then
        sudo apt update
        sudo apt install -y python3-tk
    else
        echo "[Problem] tkinter is missing and 'apt' isn't available to"
        echo "install it automatically. Please install the tkinter package"
        echo "for your distribution and run this script again."
        read -r -p "Press Enter to close..."
        exit 1
    fi
    echo
fi

# ================================================================
# Step 3: make sure the venv module is available, then create the
# virtual environment (folder "env") if it doesn't already exist.
# Everything from here on runs INSIDE this venv via env/bin/python3 -
# never the bare system $PYTHON_CMD - so package installs never need
# --break-system-packages or any other system-Python workaround, and
# so the exact same "env" folder is what you'd activate by hand in a
# separate terminal to run another script from this repo.
# ================================================================
if ! $PYTHON_CMD -m venv --help >/dev/null 2>&1; then
    echo "Installing the Python virtual environment tool (python3-venv)..."
    if command -v apt >/dev/null 2>&1; then
        sudo apt update
        sudo apt install -y python3-venv
    else
        echo "[Problem] python3-venv isn't available and 'apt' can't install"
        echo "it automatically. Please install it for your distribution and"
        echo "run this script again."
        read -r -p "Press Enter to close..."
        exit 1
    fi
    echo
fi

if [ ! -f "env/bin/python3" ]; then
    echo "Creating the virtual environment (folder: env)..."
    $PYTHON_CMD -m venv env
    echo
fi
VENV_PYTHON="env/bin/python3"

# ================================================================
# Step 4: portaudio dev headers, best-effort only. numpy and pyaudio
# generally install from prebuilt wheels these days (no compiling, no
# system library needed) - this is just a safety net for the rare case
# where no matching wheel exists for this exact platform/Python version
# and pip has to build pyaudio from source instead. Tried individually,
# and never allowed to fail the whole setup: package names vary across
# Debian releases (e.g. Debian trixie removed libatlas-base-dev and
# renamed libportaudio0 entirely), and apt aborts an ENTIRE install
# command over just one unrecognized name, so a single bad guess must
# never be allowed to block the packages that would have worked.
# ================================================================
if command -v apt >/dev/null 2>&1; then
    echo "Checking for optional audio build headers (safe to ignore any 'not found' below)..."
    for pkg in portaudio19-dev libportaudio2; do
        sudo apt install -y "$pkg" 2>/dev/null || true
    done
    echo
fi

# ================================================================
# Step 5: install everything this app needs, INSIDE the venv. No
# --break-system-packages needed here - that flag is only ever
# required when installing into the system/user Python directly,
# which a proper venv never touches.
# ================================================================
echo "Installing required packages (only takes a while the first time)..."
"$VENV_PYTHON" -m pip install --upgrade pip --quiet
if [ -f requirements.txt ]; then
    "$VENV_PYTHON" -m pip install -r requirements.txt
else
    "$VENV_PYTHON" -m pip install \
        bleak pynput requests pygame edge_impulse_linux numpy pyaudio opencv-python-headless sounddevice
fi
echo

# ================================================================
# Step 6: launch the app, using the venv's own Python.
# ================================================================
echo "Everything is ready. Starting Gesture Control Lab..."
echo "(Tip: to run another script from this repo, like neurostrike.py,"
echo " in a separate terminal at the same time, just open a new terminal"
echo " here and run: source env/bin/activate)"
echo
"$VENV_PYTHON" gui_app.py
STATUS=$?

if [ $STATUS -ne 0 ]; then
    echo
    echo "The app closed with an error (exit code $STATUS) - see the"
    echo "messages above for details, or check the Log box in whichever"
    echo "tab you were using."
    read -r -p "Press Enter to close..."
fi
