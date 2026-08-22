@echo off
setlocal enabledelayedexpansion
title Gesture Control Lab - Setup and Launch
cd /d "%~dp0"

echo ============================================
echo   Gesture Control Lab - Setup and Launch
echo ============================================
echo.
echo This window will check that Python is installed, install anything
echo else this app needs, and then start the app. You do not need to
echo do anything else - just wait, and answer any Windows prompts that
echo pop up (like "Allow this app to make changes?").
echo.
echo This always sets up (and reuses) a Python virtual environment in a
echo folder called "env" right next to this file - the SAME one described
echo in the README's manual setup instructions. That matters if you ever
echo want to run another script from this repo (like neurostrike.py) in a
echo separate window alongside the GUI: open a new Command Prompt, cd into
echo this folder, run "env\Scripts\activate", and you're in the exact same
echo environment this script just set up - no second setup needed.
echo.

REM ============================================================
REM Step 1: find a working Python. Prefer the "py" launcher (what
REM the official python.org installer sets up) over a bare "python"
REM command, which on some Windows setups is just a Microsoft Store
REM shortcut that doesn't actually work.
REM ============================================================
set PYTHON_CMD=

where py >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3 --version >nul 2>nul
    if !ERRORLEVEL!==0 set PYTHON_CMD=py -3
)

if not defined PYTHON_CMD (
    where python >nul 2>nul
    if !ERRORLEVEL!==0 (
        python --version >nul 2>nul
        if !ERRORLEVEL!==0 set PYTHON_CMD=python
    )
)

if not defined PYTHON_CMD (
    echo [Python not found on this computer]
    echo.
    echo Trying to install it automatically using Windows' built-in
    echo "winget" installer...
    where winget >nul 2>nul
    if !ERRORLEVEL!==0 (
        winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
        echo.
        echo ------------------------------------------------------------
        echo Python has been installed. Please CLOSE this window now and
        echo double-click run_windows.bat again to continue.
        echo ------------------------------------------------------------
        pause
        exit /b 0
    ) else (
        echo Could not find "winget" on this computer, so Python can't be
        echo installed automatically. Opening the official Python download
        echo page in your browser instead.
        echo.
        echo Please download and install Python, and make sure to check
        echo the box that says "Add python.exe to PATH" during setup.
        start https://www.python.org/downloads/
        echo.
        echo After installing, close this window and double-click
        echo run_windows.bat again.
        pause
        exit /b 1
    )
)

echo Found Python:
%PYTHON_CMD% --version
echo.

REM ============================================================
REM Step 2: make sure tkinter (the GUI toolkit the app is built
REM with) is available. The official python.org installer includes
REM it by default, but it can be unchecked during a custom install.
REM ============================================================
%PYTHON_CMD% -c "import tkinter" >nul 2>nul
if not %ERRORLEVEL%==0 (
    echo [Problem] Python is installed, but its GUI toolkit ^(tkinter^)
    echo is missing. Please reinstall Python from the link below and make
    echo sure "tcl/tk and IDLE" stays checked during installation.
    start https://www.python.org/downloads/
    pause
    exit /b 1
)

REM ============================================================
REM Step 3: create the virtual environment (folder "env") if it
REM doesn't already exist. Everything from here on runs INSIDE this
REM venv via env\Scripts\python.exe, so the exact same "env" folder
REM is what you'd activate by hand in a separate Command Prompt to
REM run another script from this repo (see the tip printed above).
REM ============================================================
if not exist "env\Scripts\python.exe" (
    echo Creating the virtual environment ^(folder: env^)...
    %PYTHON_CMD% -m venv env
    echo.
)
set VENV_PYTHON=env\Scripts\python.exe

REM ============================================================
REM Step 4: make sure pip is up to date, then install everything
REM this app needs from requirements.txt, INSIDE the venv.
REM ============================================================
"%VENV_PYTHON%" -m pip install --upgrade pip >nul 2>nul

echo Installing required packages (only takes a while the first time)...
if exist requirements.txt (
    "%VENV_PYTHON%" -m pip install -r requirements.txt
) else (
    "%VENV_PYTHON%" -m pip install bleak pynput requests pygame edge_impulse_linux numpy pyaudio opencv-python-headless sounddevice
)

if not %ERRORLEVEL%==0 (
    echo.
    echo [Problem] Installing packages failed - check your internet
    echo connection and try running run_windows.bat again.
    pause
    exit /b 1
)

REM ============================================================
REM Step 5: launch the app itself, using the venv's own Python.
REM ============================================================
echo.
echo Everything is ready. Starting Gesture Control Lab...
echo (Tip: to run another script from this repo, like neurostrike.py,
echo  in a separate window at the same time, just open a new Command
echo  Prompt here and run: env\Scripts\activate)
echo.
"%VENV_PYTHON%" gui_app.py

if not %ERRORLEVEL%==0 (
    echo.
    echo The app closed with an error - see the messages above for
    echo details, or check the Log box in whichever tab you were using.
    pause
)
