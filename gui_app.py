"""
gui_app.py
----------
Local desktop GUI for classify_local.py's workflow - runs directly on the
Uno Q's Linux desktop (Tkinter, ships with Python - needs the system
package `python3-tk` if it isn't already installed: `sudo apt install
python3-tk`). No browser, no web server - it's a normal GUI window.

Built for an 8th-grade classroom audience: a BeagleBoard-Imager-style
sidebar (numbered, teal, with a hover (i) tooltip on every tab explaining
what it's for in plain language) replaces the old tab-header row, and a
"Usage Guide" popup walks through the whole workflow step by step.

Replaces the typed-prompt/flag-based steps with point-and-click
screens (six sidebar tabs, in the order a student works through them):

  1. Connect  - scan for BLE devices, add them to a connect list (pick
                channels + position per device via a small dialog instead
                of typing at a prompt), then Connect & Start Streaming.
  2. Calibrate Accel - pick which connected device is the accelerometer
                source, run the rest/accelA/accelB sequence with a
                progress bar and big instruction text instead of
                terminal prompts. Only meaningful if "Use accelerometer"
                is checked in the Settings tab.
  3. Record & Send - record a gesture trial from the device(s) already
                connected in the Connect tab (same go/stop beep cues as
                record_gesture.py's CLI flow),
                save it locally under training_data/, and optionally
                stream each clean segment live to Edge Impulse's
                ingestion API - no separate terminal script needed.
  4. Settings - set model path / stride / threshold / --send-to target
                with normal form fields, and configure the two
                independent output channels (network + local keystroke),
                including the gesture/accelerometer -> key mapping
                dialogs.
  5. Train & Deploy - trigger a Studio retrain (train_model_trigger.py)
                and/or build+download the project's current model as a
                Linux binary (download_model.py), both over the Studio
                API, with live job logs instead of terminal output.
  6. Classify - Start/Stop live classification. Shows the live
                per-window log PLUS large "current gesture" / "current
                accel" indicators, since you can't easily read small
                scrolling terminal text while you're mid-gesture.

Architecture note: bleak/edge_impulse_linux are asyncio-based, but
Tkinter's mainloop is not async. This runs its own asyncio event loop on
a dedicated background thread, and every cross-thread update (device
scan results, log lines, live predictions) goes through one
queue.Queue that the Tkinter side drains on a periodic root.after()
poll - Tkinter widgets are only ever touched from the main thread.

Run it from the same folder as the other scripts:
    python3 gui_app.py
"""

import asyncio
import os
import json
import queue
import random
import socket
import select
import struct
import ipaddress
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, simpledialog
import tkinter.font as tkfont
import webbrowser

from edge_impulse_linux.runner import ImpulseRunner

import record_gesture as ei_record
import train_model_trigger as ei_train
import download_model as ei_download
from record_gesture import (
    DeviceRecorder,
    SAMPLING_RATE,
    COMMON_POSITIONS,
    REST_LABEL,
    MAX_RECORD_SECONDS,
    BEEP_COUNTDOWN_SEC,
    REACTION_DELAY_SEC,
    GESTURE_HOLD_MIN_SEC,
    GESTURE_HOLD_MAX_SEC,
    REP_INTERVAL_SEC,
    REP_INTERVAL_JITTER_SEC,
    OUTPUT_ROOT,
    EI_TEST_SPLIT,
    channel_position_sort_key,
    channels_from_name,
    discover_devices,
    next_trial_number,
    merge_and_save,
    load_dataset_index,
    save_dataset_index,
    register_session,
    _upload_segment_live,
    _warn_unknown_positions,
)
from classify_local import (
    GestureSender,
    ACCEL_PHASES,
    ACCEL_PHASE_PROMPTS,
    ACCEL_MOVE_SECONDS,
    ACCEL_HOLD_SECONDS,
    ACCEL_SETTLE_SECONDS,
    AXIS_CHOICES,
    _accel_mean_vec,
    compute_axis_calibration,
    classify_accel_state,
    _accel_send_label,
)

# pynput is only needed for the optional "send gesture as local keystroke"
# output channel. Guarded broadly (not just ModuleNotFoundError) because on
# headless boxes / some Wayland sessions it raises at import time even when
# the package itself is installed (no X server to attach to).
try:
    from pynput.keyboard import Controller as _KBController, Key as _PynputKey, KeyCode as _PynputKeyCode
    PYNPUT_AVAILABLE = True
    PYNPUT_IMPORT_ERROR = None
except Exception as _e:  # noqa: BLE001 - deliberately broad, see comment above
    PYNPUT_AVAILABLE = False
    PYNPUT_IMPORT_ERROR = str(_e)

STATE_COLORS = {
    None: "#888888",
    "rest": "#888888",
    "uncertain": "#c78a00",
}
GESTURE_ACTIVE_COLOR = "#1a7f37"
ACCEL_ACTIVE_COLOR = "#1a56db"

# Where key mappings and Settings-tab values get remembered between runs -
# a plain JSON file next to this script, so nothing extra needs to be
# installed and it's easy for a teacher/mentor to open and inspect or
# reset by hand if needed.
SETTINGS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "gesture_lab_settings.json")


# ==============================
# mDNS ("Bonjour"/"zeroconf") hostname resolution - lets the "Send to IP"
# field in Settings accept a name like "mylaptop.local" instead of a raw
# IP address. Implemented as a small direct RFC 6762 query rather than
# relying on socket.gethostbyname()/getaddrinfo(), because OS-level .local
# resolution is inconsistent: it generally works out of the box on macOS
# and on Linux desktops with avahi-daemon + libnss-mdns configured, but
# is NOT reliable on plain Windows or minimal/headless Linux images (like
# a fresh Uno Q) without extra software installed. This has no extra pip
# dependency - just the standard library.
# ==============================
_MDNS_ADDR = ("224.0.0.251", 5353)


def _mdns_encode_name(name: str) -> bytes:
    out = b""
    for label in name.strip(".").split("."):
        label_bytes = label.encode("utf-8")
        out += bytes([len(label_bytes)]) + label_bytes
    return out + b"\x00"


def _mdns_decode_name(data: bytes, offset: int):
    """Decodes a (possibly compressed, RFC 1035 sec 4.1.4) DNS name
    starting at `offset`. Returns (name, offset_after_this_field) - the
    returned offset accounts for compression pointers correctly (i.e. it
    points past the 2-byte pointer, not into the jumped-to location)."""
    labels = []
    jumped = False
    after_field_offset = offset
    hops = 0
    while True:
        if offset >= len(data):
            break
        length = data[offset]
        if length == 0:
            offset += 1
            if not jumped:
                after_field_offset = offset
            break
        if (length & 0xC0) == 0xC0:
            if offset + 1 >= len(data):
                break
            pointer = ((length & 0x3F) << 8) | data[offset + 1]
            if not jumped:
                after_field_offset = offset + 2
            offset = pointer
            jumped = True
            hops += 1
            if hops > 20:  # guard against a malformed/looping packet
                break
            continue
        offset += 1
        labels.append(data[offset:offset + length].decode("utf-8", "replace"))
        offset += length
    return ".".join(labels), after_field_offset


def _mdns_parse_a_response(data: bytes, want_name: str):
    """Pulls the first IPv4 (A record) answer for `want_name` out of a
    raw mDNS/DNS response packet. Returns an IP string, or None."""
    if len(data) < 12:
        return None
    _tid, _flags, qdcount, ancount, _nscount, _arcount = struct.unpack(">HHHHHH", data[:12])
    offset = 12
    for _ in range(qdcount):
        _name, offset = _mdns_decode_name(data, offset)
        offset += 4  # QTYPE + QCLASS
    want_name_norm = want_name.strip(".").lower()
    for _ in range(ancount):
        if offset >= len(data):
            break
        name, offset = _mdns_decode_name(data, offset)
        if offset + 10 > len(data):
            break
        rtype, _rclass, _ttl, rdlength = struct.unpack(">HHIH", data[offset:offset + 10])
        offset += 10
        rdata = data[offset:offset + rdlength]
        offset += rdlength
        if rtype == 1 and rdlength == 4:  # A record = IPv4
            if name.strip(".").lower() == want_name_norm:
                return ".".join(str(b) for b in rdata)
    return None


def _local_ipv4_addresses():
    """Best-effort list of this machine's local IPv4 addresses, one per
    active network adapter. Used so the mDNS query goes out on EVERY
    interface instead of trusting the OS to pick the single 'default'
    one - which can go briefly stale right after switching Wi-Fi
    networks, especially on a laptop with more than one adapter (Wi-Fi +
    Ethernet + a VPN's virtual adapter is a common combo that trips this
    up). No extra dependency - there's no single portable stdlib call
    that just lists interfaces, so this combines two stdlib-only tricks.
    """
    addrs = set()

    # Trick 1: "connecting" a UDP socket to a public IP sends no packets
    # (UDP is connectionless) but makes the OS pick a real route right
    # now, and getsockname() then reveals which local IP that route
    # uses - reflecting the CURRENT routing table, not a cached one.
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            addrs.add(s.getsockname()[0])
        finally:
            s.close()
    except OSError:
        pass

    # Trick 2: ask the OS for every address tied to this machine's own
    # hostname - catches additional interfaces (e.g. a second network
    # port) that trick 1's single default route would miss.
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addrs.add(info[4][0])
    except OSError:
        pass

    addrs.discard("127.0.0.1")
    return sorted(addrs)


def resolve_mdns_hostname(hostname: str, timeout: float = 3.0):
    """Resolve a .local mDNS hostname (e.g. 'mylaptop.local') to an IPv4
    address with a one-shot RFC 6762 query. Sets the "QU" (unicast
    response requested) bit, which essentially every mDNS responder
    (Bonjour, Avahi, systemd-resolved) honors - that means the reply
    comes straight back to our own socket rather than needing to join
    the multicast group to listen for it, keeping this simple and
    portable.

    Sends the query out on every local network interface (see
    _local_ipv4_addresses) rather than a single OS-chosen one, since an
    unbound socket's "default" interface pick can lag behind reality for
    a few seconds after switching networks - a laptop with Wi-Fi,
    Ethernet, and/or a VPN adapter is especially prone to this. Falls
    back to socket.gethostbyname() as a last resort, in case the OS's
    own resolver (nss-mdns/Bonjour) succeeds where this direct query
    doesn't.

    Blocking - call this off the Tk main thread (see
    App._on_resolve_send_to / the start() coroutine in
    _on_start_classify, both of which run it in a background executor).
    Returns an IP string, or None if nothing answered in time.
    """
    qname = hostname if hostname.endswith(".") else hostname + "."
    header = struct.pack(">HHHHHH", random.randint(0, 0xFFFF), 0x0000, 1, 0, 0, 0)
    question = _mdns_encode_name(qname) + struct.pack(">HH", 1, 0x8001)  # A record, QU bit set
    packet = header + question

    local_ips = _local_ipv4_addresses()
    sockets = []
    deadline = time.monotonic() + timeout
    try:
        for ip in local_ips:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.bind((ip, 0))
                s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(ip))
                s.sendto(packet, _MDNS_ADDR)
                sockets.append(s)
            except OSError:
                continue
        if not sockets:
            # Couldn't enumerate any interface explicitly - fall back to
            # a single OS-default socket rather than giving up outright.
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.sendto(packet, _MDNS_ADDR)
                sockets.append(s)
            except OSError:
                pass

        while sockets:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ready, _w, _x = select.select(sockets, [], [], remaining)
            except OSError:
                break
            for sock in ready:
                try:
                    data, _addr = sock.recvfrom(4096)
                except OSError:
                    continue
                ip = _mdns_parse_a_response(data, qname)
                if ip:
                    return ip
    finally:
        for s in sockets:
            s.close()

    # Last resort: the OS's own resolver, in case this machine has
    # OS-level mDNS support configured (nss-mdns on Linux, native on
    # macOS) that our direct query missed for some reason.
    try:
        return socket.gethostbyname(hostname)
    except OSError:
        return None


def looks_like_ip_address(text: str) -> bool:
    try:
        ipaddress.ip_address(text.strip())
        return True
    except ValueError:
        return False


# ==============================
# Local keystroke output (independent of the network GestureSender)
# ==============================
# Tkinter keysym (lowercased) -> pynput special Key name. Anything not in
# this table and exactly one character long is treated as a plain
# character key (KeyCode.from_char). Anything else is unmapped.
_SPECIAL_KEYSYM_TO_PYNPUT = {
    "space": "space", "return": "enter", "tab": "tab", "escape": "esc",
    "up": "up", "down": "down", "left": "left", "right": "right",
    "shift_l": "shift", "shift_r": "shift",
    "control_l": "ctrl", "control_r": "ctrl",
    "alt_l": "alt", "alt_r": "alt",
    "caps_lock": "caps_lock", "backspace": "backspace", "delete": "delete",
    "home": "home", "end": "end", "page_up": "page_up", "page_down": "page_down",
    "insert": "insert",
}
for _i in range(1, 13):
    _SPECIAL_KEYSYM_TO_PYNPUT[f"f{_i}"] = f"f{_i}"


def keysym_to_pynput_key(keysym: str):
    """Best-effort convert a Tkinter <Key> event keysym into a pynput
    Key/KeyCode. Returns None if it can't be resolved (unknown key, or
    pynput unavailable)."""
    if not PYNPUT_AVAILABLE or not keysym:
        return None
    low = keysym.lower()
    if low in _SPECIAL_KEYSYM_TO_PYNPUT:
        return getattr(_PynputKey, _SPECIAL_KEYSYM_TO_PYNPUT[low])
    if len(keysym) == 1:
        return _PynputKeyCode.from_char(keysym)
    return None


class KeystrokeSender:
    """Mirrors the current confirmed gesture label as a held local
    key-press, the same press-while-active/release-on-change shape as
    GestureSender.update() uses for the network channel - but talks to
    this machine's keyboard instead of a socket. Deliberately has no idea
    the network sender exists; the two are wired together only by both
    being called once per classification window in the Classify loop, so
    turning one off/on never touches the other's state.
    """

    def __init__(self, label_to_key: dict):
        if not PYNPUT_AVAILABLE:
            raise RuntimeError(
                "pynput isn't available"
                + (f" ({PYNPUT_IMPORT_ERROR})" if PYNPUT_IMPORT_ERROR else "")
                + ". Install it with: pip install pynput"
            )
        self._kb = _KBController()
        self._label_to_key = dict(label_to_key)
        self._held_label = None
        self._held_key = None
        self._lock = threading.Lock()

    def set_mapping(self, label_to_key: dict):
        """Swap the label->key table in place (e.g. edited mid-run from the
        Classify tab). Releases whatever's currently held first, since the
        old mapping's key might not even exist in the new one."""
        with self._lock:
            if self._held_key is not None:
                try:
                    self._kb.release(self._held_key)
                except Exception:
                    pass
                self._held_key = None
                self._held_label = None
            self._label_to_key = dict(label_to_key)

    def update(self, confirmed_label):
        """Call once per classification window. confirmed_label is None
        when the window was rest/uncertain/below-threshold, or when this
        output channel is currently toggled off - either way, None means
        'nothing should be held down right now'."""
        with self._lock:
            if confirmed_label == self._held_label:
                return  # no change - key (or lack of one) stays as-is
            if self._held_key is not None:
                try:
                    self._kb.release(self._held_key)
                except Exception:
                    pass
                self._held_key = None
            new_key = self._label_to_key.get(confirmed_label) if confirmed_label else None
            if new_key is not None:
                try:
                    self._kb.press(new_key)
                    self._held_key = new_key
                except Exception:
                    pass
            self._held_label = confirmed_label

    def release_all(self):
        with self._lock:
            if self._held_key is not None:
                try:
                    self._kb.release(self._held_key)
                except Exception:
                    pass
                self._held_key = None
            self._held_label = None


class KeyMappingDialog(tk.Toplevel):
    """Small editor for a label -> keyboard-key table used by a local
    keystroke output channel. Labels are typed freely (doesn't require a
    model to already be loaded); keys are captured by pressing the
    physical key rather than typed, so there's no ambiguity about key
    names. Generic enough to reuse for both the EMG-gesture keystroke
    mapping and the accelerometer keystroke mapping."""

    def __init__(self, parent, current_mapping: dict, title="Gesture -> keystroke mapping",
                 hint_text="Type the gesture label exactly as your model outputs it,\n"
                           "then click Capture and press the key you want it to trigger.",
                 default_labels=None):
        super().__init__(parent)
        self.title(title)
        self.resizable(False, False)
        self.result = None
        self._rows = []

        tk.Label(self, text=hint_text, justify="left", fg="#444444").pack(
            padx=10, pady=(10, 4), anchor="w")

        self.rows_frame = tk.Frame(self)
        self.rows_frame.pack(padx=10, pady=6)
        header = tk.Frame(self.rows_frame)
        header.grid(row=0, column=0, columnspan=4, sticky="w")
        tk.Label(header, text="Label", width=20, anchor="w").pack(side="left")
        tk.Label(header, text="Key", width=14, anchor="w").pack(side="left", padx=(6, 0))

        for label, keysym in current_mapping.items():
            self._add_row(label, keysym)
        if not current_mapping:
            for label in (default_labels or [""]):
                self._add_row(label, "")

        tk.Button(self, text="+ Add row", command=lambda: self._add_row("", "")).pack(
            padx=10, pady=(0, 6), anchor="w")

        footer = tk.Frame(self)
        footer.pack(padx=10, pady=(0, 10))
        tk.Button(footer, text="Save", width=10, command=self._on_save).pack(side="left", padx=5)
        tk.Button(footer, text="Cancel", width=10, command=self.destroy).pack(side="left", padx=5)

        self.transient(parent)
        self.grab_set()

    def _add_row(self, label_text, key_text):
        r = len(self._rows) + 1
        label_var = tk.StringVar(value=label_text)
        key_var = tk.StringVar(value=key_text)

        entry = tk.Entry(self.rows_frame, textvariable=label_var, width=20)
        entry.grid(row=r, column=0, padx=(0, 6), pady=2)
        key_entry = tk.Entry(self.rows_frame, textvariable=key_var, width=14, state="readonly")
        key_entry.grid(row=r, column=1, padx=(0, 6), pady=2)
        capture_btn = tk.Button(self.rows_frame, text="Capture", width=8)
        capture_btn.grid(row=r, column=2, padx=(0, 6), pady=2)
        remove_btn = tk.Button(self.rows_frame, text="Remove", width=8)
        remove_btn.grid(row=r, column=3, pady=2)

        def capture():
            capture_btn.config(text="Press a key...", state="disabled")

            def on_key(event):
                key_var.set(event.keysym)
                self.unbind("<Key>")
                capture_btn.config(text="Capture", state="normal")

            self.bind("<Key>", on_key)

        capture_btn.config(command=capture)

        row = {"label_var": label_var, "key_var": key_var, "widgets": (entry, key_entry, capture_btn, remove_btn)}
        remove_btn.config(command=lambda: self._remove_row(row))
        self._rows.append(row)

    def _remove_row(self, row):
        for w in row["widgets"]:
            w.destroy()
        self._rows.remove(row)

    def _on_save(self):
        mapping = {}
        for row in self._rows:
            label = row["label_var"].get().strip()
            keysym = row["key_var"].get().strip()
            if not label or not keysym:
                continue
            # Validate it resolves to a real key now (so a bad capture is
            # caught immediately), but store the plain keysym string, not
            # the resolved pynput object - that's what makes this
            # mapping JSON-serializable for saving to disk.
            if keysym_to_pynput_key(keysym) is None:
                messagebox.showerror(
                    "Unrecognized key",
                    f"Couldn't map key '{keysym}' for label '{label}'. "
                    f"Click Capture and press the key again.", parent=self)
                return
            mapping[label] = keysym
        self.result = mapping
        self.destroy()


# ==============================
# Background asyncio worker
# ==============================
class AsyncWorker:
    """Runs one asyncio event loop forever on a daemon thread. GUI code
    schedules coroutines onto it with run_coro() from the Tk thread; it
    must never be touched from anywhere else."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run_coro(self, coro):
        """Schedule coro on the worker loop; returns a concurrent.futures.Future."""
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def call_soon(self, fn, *args):
        self.loop.call_soon_threadsafe(fn, *args)


# ==============================
# "Add device" dialog (replaces the CLI's channel/position prompts)
# ==============================
class AddDeviceDialog(tk.Toplevel):
    def __init__(self, parent, ble_device):
        super().__init__(parent)
        self.title("Add device")
        self.resizable(False, False)
        self.result = None
        self.ble_device = ble_device

        guessed_channels = channels_from_name(ble_device.name or "")

        pad = {"padx": 10, "pady": 6}
        tk.Label(self, text=f"{ble_device.name}\n{ble_device.address}",
                 font=("TkDefaultFont", 10, "bold"), justify="left").grid(
            row=0, column=0, columnspan=2, sticky="w", **pad)

        tk.Label(self, text="Channels:").grid(row=1, column=0, sticky="e", **pad)
        self.channels_var = tk.IntVar(value=guessed_channels)
        tk.Spinbox(self, from_=1, to=7, textvariable=self.channels_var, width=5).grid(
            row=1, column=1, sticky="w", **pad)

        tk.Label(self, text="Position:").grid(row=2, column=0, sticky="e", **pad)
        self.position_var = tk.StringVar(value=COMMON_POSITIONS[0])
        pos_combo = ttk.Combobox(self, textvariable=self.position_var, state="readonly",
                                  values=COMMON_POSITIONS, width=28)
        pos_combo.grid(row=2, column=1, sticky="w", **pad)

        self.custom_var = tk.StringVar()
        self.custom_entry = tk.Entry(self, textvariable=self.custom_var, width=30, state="disabled")
        self.custom_entry.grid(row=3, column=1, sticky="w", padx=10)

        def on_pos_change(*_):
            if self.position_var.get() == COMMON_POSITIONS[-1]:  # "other (type your own)"
                self.custom_entry.config(state="normal")
            else:
                self.custom_entry.config(state="disabled")
        pos_combo.bind("<<ComboboxSelected>>", on_pos_change)

        btns = tk.Frame(self)
        btns.grid(row=4, column=0, columnspan=2, pady=(6, 10))
        tk.Button(btns, text="Add", width=10, command=self._on_ok).pack(side="left", padx=5)
        tk.Button(btns, text="Cancel", width=10, command=self.destroy).pack(side="left", padx=5)

        self.transient(parent)
        self.grab_set()

    def _on_ok(self):
        position = self.position_var.get()
        if position == COMMON_POSITIONS[-1]:
            position = self.custom_var.get().strip()
            if not position:
                messagebox.showerror("Position required", "Type a custom position name.", parent=self)
                return
        self.result = {"channels": self.channels_var.get(), "position": position}
        self.destroy()


# ==============================
# Sidebar UI: colors, logo, per-tab help text, tooltips, nav rows
# ==============================
# Palette: the sidebar LAYOUT (numbered rows, badge circles) took cues
# from the BeagleBoard Imager, but the color scheme here is deliberately
# different - indigo for navigation/primary actions, amber for secondary
# actions, rose for stop/danger - so it doesn't look like a reskin.
UI_PRIMARY = "#4F46E5"        # indigo - nav rows, primary buttons, links
UI_PRIMARY_DARK = "#3730A3"   # darker indigo - headings, active-state text
UI_PRIMARY_WASH = "#EEF0FF"   # pale lavender - active-row fill, live-value boxes
UI_ACCENT = "#D97706"         # amber - secondary sidebar buttons (Usage Guide, Get Help)
UI_ACCENT_DARK = "#B45309"    # darker amber - hover state
UI_DANGER = "#E11D48"         # rose - Stop button, warnings
UI_BG = "#FFFFFF"
UI_SIDEBAR_BG = "#FFFFFF"
UI_TOPBAR_BG = "#EDEDED"
UI_TEXT_GREY = "#555555"

# Small, plain-language explanations for 8th-grade users. Shown as a
# tooltip when hovering the (i) icon next to each sidebar tab, and reused
# in the "Usage Guide" popup. Each one also says plainly when that step
# can be skipped, since not every project needs every step (e.g. you
# don't need the accelerometer, or you might already have a model).
TAB_INFO = {
    "connect":   ("Step 1: Connect",
                  "Find your sensor here and connect it to your computer.\n"
                  "Always do this step first, before anything else - every\n"
                  "other tab needs a connected device to work."),
    "calibrate": ("Step 2: Calibrate Accel",
                  "Teach the computer what 'moving up' and 'moving down'\n"
                  "feel like on your NPG Armband.\n"
                  "SKIP THIS if you're not using the accelerometer - just\n"
                  "leave 'Use accelerometer' unchecked in Settings."),
    "record":    ("Step 3: Record & Send",
                  "Record examples of your gestures - like making a fist\n"
                  "or a pinch - so the computer can learn to recognize them.\n"
                  "SKIP THIS if you already have a trained model file (.eim) -\n"
                  "just load it in Settings and go straight to Classify."),
    "train":     ("Step 4: Train & Deploy",
                  "Send your recordings to the cloud (Edge Impulse) to train\n"
                  "a smart 'gesture brain', then download it so you can use\n"
                  "it here.\n"
                  "SKIP THIS too if you already have a trained model file (.eim)."),
    "settings":  ("Step 5: Settings",
                  "Pick your trained model, and choose where your gestures\n"
                  "go: over Wi-Fi to another computer, or as keyboard keys\n"
                  "right here on this one. Always check this before Classify."),
    "classify":  ("Step 6: Classify",
                  "Turn on live gesture detection and watch the computer\n"
                  "guess your gestures in real time!"),
}

# The Upside Down Labs logo, embedded as base64 PNG so the app stays a
# single self-contained file (no external image asset to lose track of).
UDL_LOGO_PNG_B64 = (
    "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"
    "7HRVAAAAAElFTkSuQmCC"
)


class Tooltip:
    """Small hover tooltip: a borderless Toplevel that appears near the
    cursor while hovering `widget`, and disappears on <Leave>. Kept
    separate from any single widget so it can be reused for every (i)
    icon in the sidebar."""

    def __init__(self, widget, text, wraplength=260):
        self.widget = widget
        self.text = text
        self.wraplength = wraplength
        self.tip = None
        widget.bind("<Enter>", self._show)
        widget.bind("<Leave>", self._hide)

    def _show(self, _event=None):
        if self.tip is not None:
            return
        x = self.widget.winfo_rootx() + self.widget.winfo_width() + 8
        y = self.widget.winfo_rooty()
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        frame = tk.Frame(self.tip, bg=UI_PRIMARY, bd=0)
        frame.pack()
        inner = tk.Label(frame, text=self.text, justify="left", bg="#FFFDF2",
                          fg="#333333", font=("TkDefaultFont", 11),
                          wraplength=self.wraplength, padx=10, pady=8)
        inner.pack(padx=2, pady=2)

    def _hide(self, _event=None):
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


class InfoIcon(tk.Canvas):
    """The little teal (i) circle used next to each sidebar tab. Hovering
    it (not the whole row) shows the tooltip, so it doesn't fight with
    clicking the row to switch tabs."""

    def __init__(self, parent, tooltip_text, size=18, wraplength=260, **kwargs):
        super().__init__(parent, width=size, height=size, bg=parent["bg"],
                          highlightthickness=0, **kwargs)
        r = size / 2
        self.create_oval(1, 1, size - 1, size - 1, fill=UI_PRIMARY, outline="")
        self.create_text(r, r, text="i", fill="white",
                          font=("TkDefaultFont", 10, "bold italic"))
        Tooltip(self, tooltip_text, wraplength=wraplength)
        self.config(cursor="question_arrow" if sys.platform == "win32" else "hand2")


class NavItem(tk.Frame):
    """One numbered row in the sidebar (matches the reference design's
    rounded, teal-outlined, numbered-badge rows). Click anywhere on the
    row except the (i) icon to switch tabs; hover the (i) icon for a
    plain-language explanation of what that tab is for."""

    def __init__(self, parent, number, label_text, tooltip_key, on_click):
        super().__init__(parent, bg=UI_SIDEBAR_BG, highlightbackground=UI_PRIMARY,
                          highlightcolor=UI_PRIMARY, highlightthickness=2, bd=0)
        self._on_click = on_click
        self.active = False

        badge = tk.Canvas(self, width=28, height=28, bg=UI_SIDEBAR_BG,
                           highlightthickness=0)
        badge.create_oval(1, 1, 27, 27, fill=UI_PRIMARY, outline="")
        badge.create_text(14, 14, text=str(number), fill="white",
                           font=("TkDefaultFont", 12, "bold"))
        badge.pack(side="left", padx=(10, 8), pady=8)

        title, tip_text = TAB_INFO[tooltip_key]
        self.label = tk.Label(self, text=label_text, bg=UI_SIDEBAR_BG, fg=UI_PRIMARY,
                               font=("TkDefaultFont", 13, "bold"), anchor="w")
        self.label.pack(side="left", fill="x", expand=True, pady=8)

        icon = InfoIcon(self, tip_text)
        icon.pack(side="right", padx=(4, 10))

        for w in (self, badge, self.label):
            w.bind("<Button-1>", lambda _e: self._on_click())
            w.bind("<Enter>", self._on_hover)
            w.bind("<Leave>", self._on_unhover)

    def _on_hover(self, _event=None):
        if not self.active:
            self.config(bg=UI_PRIMARY_WASH)
            self.label.config(bg=UI_PRIMARY_WASH)

    def _on_unhover(self, _event=None):
        if not self.active:
            self.config(bg=UI_SIDEBAR_BG)
            self.label.config(bg=UI_SIDEBAR_BG)

    def set_active(self, active: bool):
        self.active = active
        bg = UI_PRIMARY_WASH if active else UI_SIDEBAR_BG
        self.config(bg=bg)
        self.label.config(bg=bg)


class SidebarButton(tk.Frame):
    """A full-width mustard action button, matching the reference
    design's 'Format Media' / 'Usage Guide' style rows at the bottom of
    the sidebar."""

    def __init__(self, parent, text, command, icon="\u2139"):
        super().__init__(parent, bg=UI_ACCENT, cursor="hand2")
        self._command = command
        lbl = tk.Label(self, text=f"{icon}  {text}", bg=UI_ACCENT, fg="white",
                        font=("TkDefaultFont", 12, "bold"), anchor="w", padx=14, pady=10)
        lbl.pack(fill="x")
        for w in (self, lbl):
            w.bind("<Button-1>", lambda _e: self._command())
            w.bind("<Enter>", lambda _e: self.config(bg=UI_ACCENT_DARK) or lbl.config(bg=UI_ACCENT_DARK))
            w.bind("<Leave>", lambda _e: self.config(bg=UI_ACCENT) or lbl.config(bg=UI_ACCENT))


# ==============================
# Main application
# ==============================
class App:
    def __init__(self, root):
        self.root = root
        root.title("Gesture Control Lab - by Upside Down Labs")
        root.geometry("1360x760")
        root.minsize(1100, 640)
        root.configure(bg=UI_BG)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Bump the default named fonts (affects every plain tk widget and
        # most ttk widgets app-wide) up from the usual tiny 9pt default -
        # this app is built for 8th-grade students, so bigger, easy-to-read
        # text matters more here than screen real estate.
        for font_name, size in (("TkDefaultFont", 12), ("TkTextFont", 12),
                                 ("TkHeadingFont", 13), ("TkMenuFont", 12)):
            try:
                tkfont.nametofont(font_name).configure(size=size)
            except tk.TclError:
                pass

        self.worker = AsyncWorker()
        self.msg_queue = queue.Queue()

        # ---- session state ----
        self.found_devices = []          # last discover_devices() result
        self.connect_list = []           # list of dicts: {ble_device, channels, position}
        self.recorders = []              # DeviceRecorder objects, once connected
        self.connected = False
        self.accel_recorder = None
        self.accel_calibration = None
        self._accel_streaming_started = set()  # id(recorder) for recorders whose accel
                                                # stream is already subscribed - lets
                                                # calibration be redone without re-subscribing
        self._recorder_last_seen = {}    # id(recorder) -> (row_count, monotonic_time),
                                          # used by the disconnect watchdog's staleness check
        self.device_nicknames = {}       # short nickname (e.g. "aman") -> full hostname/IP
                                          # to actually connect to (e.g. "aman-hpzbook14ug6.local")
        self.runner = None
        self.sender = None                # network GestureSender, once classify starts
        self.keystroke_sender = None      # local KeystrokeSender for EMG gesture labels
        self.key_mapping = {}             # EMG gesture label -> pynput Key/KeyCode
        self.accel_keystroke_sender = None  # local KeystrokeSender for accelA/accelB, independent
        self.accel_key_mapping = {}         # "accelA"/"accelB" -> pynput Key/KeyCode
        self.classify_stop_event = None  # asyncio.Event, lives on the worker loop
        self.classify_running = False

        # ---- record tab state ----
        self.record_stop_event = None    # asyncio.Event, lives on the worker loop
        self.recording_running = False

        self._build_ui()
        self._apply_loaded_settings()
        self.root.after(50, self._poll_queue)
        self.root.after(1500, self._watchdog_tick)

    # ---------------------------------------------------------------
    # UI construction
    # ---------------------------------------------------------------
    def _build_ui(self):
        # ---- top title bar (matches the reference design's light-grey
        # title strip) ----
        topbar = tk.Frame(self.root, bg=UI_TOPBAR_BG, height=42)
        topbar.pack(side="top", fill="x")
        topbar.pack_propagate(False)
        tk.Label(topbar, text="\U0001F9BE  Gesture Control Lab", bg=UI_TOPBAR_BG,
                 fg="#333333", font=("TkDefaultFont", 14, "bold")).pack(pady=6)

        # ---- bottom status bar ----
        self.status_var = tk.StringVar(value="Not connected.")
        status_bar = tk.Label(self.root, textvariable=self.status_var, anchor="w",
                               bg="#eeeeee", padx=8, pady=4)
        status_bar.pack(side="bottom", fill="x")

        # ---- body: sidebar (left) + content area (right) ----
        body = tk.Frame(self.root, bg=UI_BG)
        body.pack(side="top", fill="both", expand=True)

        sidebar = tk.Frame(body, bg=UI_SIDEBAR_BG, width=290)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        content = tk.Frame(body, bg=UI_BG)
        content.pack(side="left", fill="both", expand=True)

        # ---- sidebar: numbered nav rows, in the requested order ----
        nav_defs = [
            ("connect",   "Connect"),
            ("calibrate", "Calibrate Accel"),
            ("record",    "Record & Send"),
            ("train",     "Train & Deploy"),
            ("settings",  "Settings"),
            ("classify",  "Classify"),
        ]
        nav_top = tk.Frame(sidebar, bg=UI_SIDEBAR_BG)
        nav_top.pack(side="top", fill="x", padx=10, pady=(14, 4))

        self.nav_items = {}
        for i, (key, label) in enumerate(nav_defs, start=1):
            item = NavItem(nav_top, i, label, key, on_click=(lambda k=key: self._select_tab(k)))
            item.pack(fill="x", pady=4)
            self.nav_items[key] = item

        # ---- sidebar: mustard action buttons (Usage Guide / Get Help) ----
        actions = tk.Frame(sidebar, bg=UI_SIDEBAR_BG)
        actions.pack(side="top", fill="x", padx=0, pady=(16, 0))
        SidebarButton(actions, "Usage Guide", self._show_usage_guide, icon="\U0001F4D6").pack(
            fill="x", pady=(2, 2))
        SidebarButton(actions, "Get Help", self._show_help, icon="\U0001F64B").pack(
            fill="x", pady=(2, 2))

        # ---- sidebar footer: logo ----
        footer = tk.Frame(sidebar, bg=UI_SIDEBAR_BG)
        footer.pack(side="bottom", fill="x", pady=14)
        try:
            self._logo_img = tk.PhotoImage(data=UDL_LOGO_PNG_B64)
            # Reference logo was rendered at 340px wide; scale down to fit
            # a ~260px sidebar with margin.
            self._logo_img = self._logo_img.subsample(2, 2)
            tk.Label(footer, image=self._logo_img, bg=UI_SIDEBAR_BG).pack()
        except tk.TclError:
            tk.Label(footer, text="Upside Down Labs", bg=UI_SIDEBAR_BG,
                     fg=UI_TEXT_GREY, font=("TkDefaultFont", 10)).pack()

        # ---- content area: one frame per tab, stacked and swapped with
        # tkraise() instead of a ttk.Notebook, so we can drive selection
        # from the sidebar's nav rows instead of notebook tab headers ----
        self.tab_connect = tk.Frame(content, bg=UI_BG)
        self.tab_calibrate = tk.Frame(content, bg=UI_BG)
        self.tab_record = tk.Frame(content, bg=UI_BG)
        self.tab_settings = tk.Frame(content, bg=UI_BG)
        self.tab_train = tk.Frame(content, bg=UI_BG)
        self.tab_classify = tk.Frame(content, bg=UI_BG)
        self._tab_frames = {
            "connect": self.tab_connect,
            "calibrate": self.tab_calibrate,
            "record": self.tab_record,
            "settings": self.tab_settings,
            "train": self.tab_train,
            "classify": self.tab_classify,
        }
        for frame in self._tab_frames.values():
            frame.place(relx=0, rely=0, relwidth=1, relheight=1)

        self._build_connect_tab()
        self._build_calibrate_tab()
        self._build_settings_tab()
        self._build_classify_tab()
        self._build_record_tab()
        self._build_train_tab()

        # Log widgets are keyed by "target" so _log()/_dispatch() can route
        # a message to whichever tab's log box it belongs to (each tab built
        # above creates its own Text widget - see _build_*_tab()).
        self._log_widgets = {
            "classify": self.log_text,
            "record": self.record_log_text,
            "train": self.train_log_text,
        }

        self.current_tab_key = None
        self._select_tab("connect")

    def _select_tab(self, key):
        if key not in self._tab_frames:
            return
        self.current_tab_key = key
        self._tab_frames[key].tkraise()
        for k, item in self.nav_items.items():
            item.set_active(k == key)

    def _show_usage_guide(self):
        win = tk.Toplevel(self.root)
        win.title("Usage Guide")
        win.configure(bg=UI_BG)
        win.geometry("620x600")
        win.minsize(480, 300)
        tk.Label(win, text="\U0001F9BE  How to use Gesture Control Lab", bg=UI_BG,
                 font=("TkDefaultFont", 15, "bold"), fg=UI_PRIMARY_DARK).pack(
            anchor="w", padx=16, pady=(16, 10))

        # Scrollable body - a fixed-height popup can't safely assume how
        # tall 6 steps of wrapped text will render on every system (font
        # metrics vary, e.g. between this dev machine and the Uno Q), so
        # this scrolls instead of risking clipped content at the bottom.
        outer = tk.Frame(win, bg=UI_BG)
        outer.pack(fill="both", expand=True, padx=(16, 0))
        canvas = tk.Canvas(outer, bg=UI_BG, highlightthickness=0)
        vscroll = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        vscroll.pack(side="right", fill="y")

        body = tk.Frame(canvas, bg=UI_BG)
        body_window = canvas.create_window((0, 0), window=body, anchor="nw")

        def _on_body_configure(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
        body.bind("<Configure>", _on_body_configure)

        def _on_canvas_configure(event):
            canvas.itemconfig(body_window, width=event.width)
        canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        win.protocol("WM_DELETE_WINDOW", lambda: (canvas.unbind_all("<MouseWheel>"), win.destroy()))

        for i, key in enumerate(("connect", "calibrate", "record", "train", "settings", "classify"), start=1):
            title, text = TAB_INFO[key]
            row = tk.Frame(body, bg=UI_BG)
            row.pack(fill="x", pady=8, padx=(0, 16))
            badge = tk.Canvas(row, width=26, height=26, bg=UI_BG, highlightthickness=0)
            badge.create_oval(1, 1, 25, 25, fill=UI_PRIMARY, outline="")
            badge.create_text(13, 13, text=str(i), fill="white", font=("TkDefaultFont", 11, "bold"))
            badge.pack(side="left", anchor="n", padx=(0, 10))
            text_col = tk.Frame(row, bg=UI_BG)
            text_col.pack(side="left", fill="x", expand=True)
            tk.Label(text_col, text=title, bg=UI_BG, fg=UI_PRIMARY_DARK,
                     font=("TkDefaultFont", 12, "bold"), anchor="w").pack(fill="x")
            tk.Label(text_col, text=text, bg=UI_BG, fg="#333333", justify="left",
                     font=("TkDefaultFont", 11), anchor="w", wraplength=460).pack(fill="x")

        tk.Button(win, text="Got it!",
                  command=lambda: (canvas.unbind_all("<MouseWheel>"), win.destroy()),
                  bg=UI_PRIMARY, fg="white", font=("TkDefaultFont", 12, "bold"),
                  relief="flat", padx=16, pady=6).pack(pady=14)

    def _show_help(self):
        win = tk.Toplevel(self.root)
        win.title("Get Help")
        win.configure(bg=UI_BG)
        # No fixed geometry() here on purpose - letting the window size
        # itself to its packed content avoids guessing pixel dimensions
        # that depend on font metrics, which vary between this dev
        # machine and the target (Uno Q) and caused clipping before.
        tk.Label(win, text="\U0001F64B  Need a hand?", bg=UI_BG,
                 font=("TkDefaultFont", 15, "bold"), fg=UI_PRIMARY_DARK).pack(
            anchor="w", padx=16, pady=(16, 10))
        tk.Label(win, text="Stuck on a step? Here's what to try:\n\n"
                            "1. Hover the (i) icon next to any tab for a quick reminder.\n"
                            "2. Open the Usage Guide button for the full walkthrough.\n"
                            "3. Ask your teacher or mentor for help.\n"
                            "4. Check the Log box in each tab - it often explains\n"
                            "   exactly what went wrong.",
                 bg=UI_BG, fg="#333333", justify="left", font=("TkDefaultFont", 11),
                 wraplength=380).pack(anchor="w", padx=16)
        tk.Button(win, text="Thanks!", command=win.destroy, bg=UI_PRIMARY, fg="white",
                  font=("TkDefaultFont", 12, "bold"), relief="flat", padx=16, pady=6).pack(pady=14)
        win.update_idletasks()
        win.minsize(win.winfo_width(), win.winfo_height())

    # ---------------------------------------------------------------
    # Small reusable helpers used throughout the tab builders below:
    # an (i) tooltip icon for a single field/button, a "you can skip
    # this" tip banner, and a clickable link that opens a browser.
    # ---------------------------------------------------------------
    def _info(self, parent, text, wraplength=280):
        """An (i) icon that shows `text` on hover. `parent` must be a
        widget with an explicit bg= set (InfoIcon reads it to match)."""
        return InfoIcon(parent, text, wraplength=wraplength)

    def _tip_banner(self, parent, text):
        """A pale yellow callout box - used to tell students plainly when
        a whole step/tab can be skipped, so they don't feel like they
        have to do every single thing in order."""
        banner = tk.Frame(parent, bg="#FFF6DA", highlightbackground="#E8C468",
                           highlightthickness=1, bd=0)
        tk.Label(banner, text=text, bg="#FFF6DA", fg="#7A5B00", justify="left",
                 font=("TkDefaultFont", 11), wraplength=900, padx=10, pady=8).pack(
            anchor="w")
        return banner

    def _link_label(self, parent, text, url, bg=None):
        """A clickable, underlined 'link' that opens `url` in the
        system's default browser. Used to point at Edge Impulse's own
        documentation instead of us trying to re-explain their whole API."""
        bg = bg if bg is not None else parent["bg"]
        font = tkfont.Font(family="TkDefaultFont", size=11, underline=True)
        lbl = tk.Label(parent, text=text, bg=bg, fg=UI_PRIMARY_DARK, font=font, cursor="hand2")
        lbl.bind("<Button-1>", lambda _e: webbrowser.open(url))
        return lbl

    @staticmethod
    def _resolve_key_mapping(mapping):
        """Turn the saved/JSON-safe {label: keysym string} mapping into
        the {label: pynput Key/KeyCode} shape KeystrokeSender actually
        needs. Anything that no longer resolves (e.g. edited by hand in
        the JSON file into nonsense) is silently dropped rather than
        crashing classification."""
        resolved = {}
        for label, keysym in mapping.items():
            key_obj = keysym_to_pynput_key(keysym)
            if key_obj is not None:
                resolved[label] = key_obj
        return resolved

    # ---------------------------------------------------------------
    # Settings persistence (JSON file next to this script). Saves the
    # key mappings and the Settings-tab fields so a student doesn't have
    # to redo everything every time they reopen the app - it's loaded
    # back in as the starting point, and every field stays fully
    # editable, so "keep using it" is just "do nothing" and "change it"
    # is just "edit the field/mapping like normal."
    # ---------------------------------------------------------------
    def _load_settings(self):
        if not os.path.exists(SETTINGS_PATH):
            return {}
        try:
            with open(SETTINGS_PATH, "r") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return {}
            return data
        except Exception as e:
            self._log(f"Couldn't read saved settings ({SETTINGS_PATH}): {e}")
            return {}

    def _apply_loaded_settings(self):
        cfg = self._load_settings()
        if not cfg:
            return
        self.key_mapping = cfg.get("key_mapping", {}) or {}
        self.accel_key_mapping = cfg.get("accel_key_mapping", {}) or {}
        self.device_nicknames = cfg.get("device_nicknames", {}) or {}
        if self.key_mapping:
            self.keymap_summary_var.set(
                ", ".join(f"{lbl}->{ks}" for lbl, ks in self.key_mapping.items()))
        if self.accel_key_mapping:
            self.accel_keymap_summary_var.set(
                ", ".join(f"{lbl}->{ks}" for lbl, ks in self.accel_key_mapping.items()))
        self._refresh_nickname_combo()

        if cfg.get("model_path"):
            self.model_path_var.set(cfg["model_path"])
        if "stride_ms" in cfg:
            self.stride_var.set(cfg["stride_ms"])
        if "threshold" in cfg:
            self.threshold_var.set(cfg["threshold"])
        if "send_to" in cfg:
            self.send_to_var.set(cfg["send_to"])
        if "send_port" in cfg:
            self.send_port_var.set(cfg["send_port"])
        if "use_accel" in cfg:
            self.use_accel_var.set(cfg["use_accel"])
        if "use_network" in cfg:
            self.use_network_var.set(cfg["use_network"])
        if "use_keystroke" in cfg:
            self.use_keystroke_var.set(cfg["use_keystroke"])

        self._log(f"Restored previous settings from {os.path.basename(SETTINGS_PATH)} "
                  f"- change anything in Settings, or the key mapping dialogs, any time.")

    def _save_settings(self):
        data = {
            "key_mapping": self.key_mapping,
            "accel_key_mapping": self.accel_key_mapping,
            "device_nicknames": self.device_nicknames,
            "model_path": self.model_path_var.get(),
            "stride_ms": self.stride_var.get(),
            "threshold": self.threshold_var.get(),
            "send_to": self.send_to_var.get(),
            "send_port": self.send_port_var.get(),
            "use_accel": self.use_accel_var.get(),
            "use_network": self.use_network_var.get(),
            "use_keystroke": self.use_keystroke_var.get(),
        }
        try:
            with open(SETTINGS_PATH, "w") as fh:
                json.dump(data, fh, indent=2)
        except Exception as e:
            self._log(f"Couldn't save settings to {SETTINGS_PATH}: {e}")

    def _build_connect_tab(self):
        f = self.tab_connect
        tk.Label(f, text="\U0001F50C  Connect", bg=UI_BG, fg=UI_PRIMARY_DARK,
                 font=("TkDefaultFont", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        tk.Label(f, text="Find your NPG Armband and connect it. Do this first, every time -\n"
                          "every other tab needs a connected device to work.",
                 bg=UI_BG, fg=UI_TEXT_GREY, justify="left").pack(anchor="w", padx=16, pady=(0, 10))

        top = tk.Frame(f, bg=UI_BG)
        top.pack(fill="x", padx=16, pady=(0, 10))
        tk.Button(top, text="Scan for devices", command=self._on_scan).pack(side="left")
        self._info(top, "Looks for nearby NPG Armbands that are turned on\n"
                         "and in range. If nothing shows up, check the device is powered\n"
                         "on and its light is blinking.").pack(side="left", padx=(6, 0))
        self.scan_status_var = tk.StringVar(value="")
        tk.Label(top, textvariable=self.scan_status_var, bg=UI_BG).pack(side="left", padx=10)

        mid = tk.Frame(f, bg=UI_BG)
        mid.pack(fill="both", expand=True, padx=16, pady=5)

        left = tk.LabelFrame(mid, text="Discovered devices", bg=UI_BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 5))
        self.found_listbox = tk.Listbox(left, height=10)
        self.found_listbox.pack(fill="both", expand=True, padx=5, pady=5)
        add_row = tk.Frame(left, bg=UI_BG)
        add_row.pack(pady=(0, 5))
        tk.Button(add_row, text="Add to connect list ->", command=self._on_add_device).pack(side="left")
        self._info(add_row, "Click a device in the list above first, then click this to\n"
                             "add it to your connect list on the right. You'll be asked how\n"
                             "many channels it has and where it's worn (e.g. 'forearm').").pack(
            side="left", padx=(6, 0))

        right = tk.LabelFrame(mid, text="Connect list (dev1 first)", bg=UI_BG)
        right.pack(side="left", fill="both", expand=True, padx=(5, 0))
        cols = ("order", "name", "channels", "position", "status")
        self.connect_tree = ttk.Treeview(right, columns=cols, show="headings", height=10)
        for c, w in zip(cols, (55, 180, 80, 140, 130)):
            self.connect_tree.heading(c, text=c.capitalize())
            self.connect_tree.column(c, width=w, anchor="w")
        self.connect_tree.pack(fill="both", expand=True, padx=5, pady=5)
        row_btns = tk.Frame(right, bg=UI_BG)
        row_btns.pack(pady=(0, 5))
        tk.Button(row_btns, text="Remove", command=self._on_remove_device).pack(side="left", padx=3)
        tk.Button(row_btns, text="Move up", command=lambda: self._on_move_device(-1)).pack(side="left", padx=3)
        tk.Button(row_btns, text="Move down", command=lambda: self._on_move_device(1)).pack(side="left", padx=3)
        self._info(row_btns, "The order here matters if you have more than one device -\n"
                              "the first one becomes 'dev1', the second 'dev2', and so on.\n"
                              "Use Move up/down to change which is which.").pack(side="left", padx=(6, 0))

        bottom = tk.Frame(f, bg=UI_BG)
        bottom.pack(fill="x", padx=16, pady=10)
        self.connect_btn = tk.Button(bottom, text="Connect & Start Streaming",
                                      command=self._on_connect, state="disabled")
        self.connect_btn.pack(side="left")
        self._info(bottom, "Connects to every device in your connect list and starts\n"
                            "streaming sensor data. Wait for the status bar at the very\n"
                            "bottom of the window to say 'Connected' before moving on.").pack(
            side="left", padx=(6, 16))
        self.disconnect_btn = tk.Button(bottom, text="Disconnect", command=self._on_disconnect,
                                         state="disabled")
        self.disconnect_btn.pack(side="left")
        self._info(bottom, "Cleanly disconnects all devices. If a device loses connection\n"
                            "on its own (e.g. battery died, went out of range), Gesture\n"
                            "Control Lab notices automatically and tells you - you don't\n"
                            "have to click this yourself in that case.").pack(side="left", padx=(6, 0))

    def _build_calibrate_tab(self):
        f = self.tab_calibrate
        tk.Label(f, text="\U0001F4D0  Calibrate Accel", bg=UI_BG, fg=UI_PRIMARY_DARK,
                 font=("TkDefaultFont", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        tk.Label(f, text="Teach the computer what your arm movements look like on the\n"
                          "NPG Armband, so it can tell 'up' and 'down' apart.",
                 bg=UI_BG, fg=UI_TEXT_GREY, justify="left").pack(anchor="w", padx=16, pady=(0, 6))
        self._tip_banner(f, "\U0001F4A1 Not using the accelerometer at all? You can skip this "
                             "whole tab - just leave 'Use accelerometer' unchecked in "
                             "Settings, and go straight to Record & Send or Classify.").pack(
            fill="x", padx=16, pady=(0, 10))

        top = tk.Frame(f, bg=UI_BG)
        top.pack(fill="x", padx=16, pady=(0, 6))
        tk.Label(top, text="Accel device:", bg=UI_BG).pack(side="left")
        self.accel_device_var = tk.StringVar()
        self.accel_device_combo = ttk.Combobox(top, textvariable=self.accel_device_var,
                                                state="readonly", width=40)
        self.accel_device_combo.pack(side="left", padx=8)
        self._info(top, "If you have more than one sensor connected, pick the one that's\n"
                         "actually the NPG Armband that has the motion sensor in it.").pack(
            side="left")

        axis_row = tk.Frame(f, bg=UI_BG)
        axis_row.pack(fill="x", padx=16, pady=(0, 4))
        tk.Label(axis_row, text="Movement that triggers accelA/accelB:", bg=UI_BG).pack(side="left")
        self.axis_var = tk.StringVar(value="updown")
        for key, info in AXIS_CHOICES.items():
            tk.Radiobutton(axis_row, text=info["label"], variable=self.axis_var,
                            value=key, bg=UI_BG).pack(side="left", padx=8)
        self._info(axis_row, "Choose the direction you'll actually move your arm/hand in.\n"
                              "Only this one axis gets used - accelA fires past one threshold,\n"
                              "accelB past the other, and 'rest' is anywhere in between.",
                   wraplength=320).pack(side="left", padx=4)

        btn_row = tk.Frame(f, bg=UI_BG)
        btn_row.pack(fill="x", padx=16, pady=10)
        self.calibrate_btn = tk.Button(btn_row, text="Start calibration", command=self._on_calibrate,
                                        state="disabled")
        self.calibrate_btn.pack(side="left")
        self._info(btn_row, "Walks you through 3 short holds: resting still, moving to\n"
                             "accelA, and moving to accelB. You can click this again any\n"
                             "time to redo calibration - it always re-measures from scratch,\n"
                             "even on a device you already calibrated before.",
                   wraplength=320).pack(side="left", padx=(6, 0))

        mid = tk.Frame(f, bg=UI_BG)
        mid.pack(fill="x", padx=16, pady=15)
        self.calib_phase_var = tk.StringVar(value="Not calibrated yet.")
        tk.Label(mid, textvariable=self.calib_phase_var, bg=UI_BG,
                 font=("TkDefaultFont", 16, "bold")).pack()
        self.calib_progress = ttk.Progressbar(mid, orient="horizontal", length=400, mode="determinate")
        self.calib_progress.pack(pady=15)

        results = tk.LabelFrame(f, text="Captured values (raw accel units, chosen axis only)", bg=UI_BG)
        results.pack(fill="x", padx=16, pady=10)
        self.calib_result_labels = {}
        for phase in ACCEL_PHASES:
            row = tk.Frame(results, bg=UI_BG)
            row.pack(fill="x", padx=5, pady=2)
            tk.Label(row, text=f"{phase}:", width=10, anchor="w", bg=UI_BG).pack(side="left")
            var = tk.StringVar(value="-")
            tk.Label(row, textvariable=var, bg=UI_BG).pack(side="left")
            self.calib_result_labels[phase] = var

        self.calib_threshold_var = tk.StringVar(value="")
        tk.Label(results, textvariable=self.calib_threshold_var, fg="#1a56db", bg=UI_BG).pack(
            anchor="w", padx=5, pady=(6, 2))

    # ---------------------------------------------------------------
    # Tab 5: Settings
    # ---------------------------------------------------------------
    def _build_settings_tab(self):
        f = self.tab_settings
        tk.Label(f, text="\u2699\ufe0f  Settings", bg=UI_BG, fg=UI_PRIMARY_DARK,
                 font=("TkDefaultFont", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        tk.Label(f, text="Choose your trained model and where your gestures get sent.\n"
                          "Always check this tab before going to Classify.",
                 bg=UI_BG, fg=UI_TEXT_GREY, justify="left").pack(anchor="w", padx=16, pady=(0, 6))
        self._tip_banner(f, "\U0001F4A1 Not using the accelerometer? Just leave 'Use "
                             "accelerometer' below unchecked - you can skip the Calibrate "
                             "Accel tab entirely.").pack(fill="x", padx=16, pady=(0, 10))

        form = tk.LabelFrame(f, text="Model & classification", bg=UI_BG)
        form.pack(fill="x", padx=16, pady=6)

        r = 0
        tk.Label(form, text="Model file (.eim):", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.model_path_var = tk.StringVar()
        tk.Entry(form, textvariable=self.model_path_var, width=50).grid(row=r, column=1, sticky="w")
        tk.Button(form, text="Browse...", command=self._on_browse_model).grid(row=r, column=2, padx=6)
        self._info(form, "The trained gesture-recognition file, ending in .eim. You get\n"
                          "this from Train & Deploy's 'Download Model' button, or it may\n"
                          "already be on this computer if someone trained one before.",
                   wraplength=340).grid(row=r, column=3, sticky="w", padx=4)

        r += 1
        tk.Label(form, text="Stride (ms):", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.stride_var = tk.IntVar(value=200)
        tk.Spinbox(form, from_=20, to=5000, increment=10, textvariable=self.stride_var, width=10).grid(
            row=r, column=1, sticky="w")
        self._info(form, "How often (in milliseconds) the model re-checks the sensor and\n"
                          "makes a new guess. Smaller = reacts faster but uses more CPU;\n"
                          "200ms (5 times a second) is a good starting point.",
                   wraplength=340).grid(row=r, column=3, sticky="w", padx=4)

        r += 1
        tk.Label(form, text="Confidence threshold (0-1):", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.threshold_var = tk.DoubleVar(value=0.99)
        tk.Spinbox(form, from_=0.0, to=1.0, increment=0.01, textvariable=self.threshold_var, width=10).grid(
            row=r, column=1, sticky="w")
        self._info(form, "How sure the model has to be before it 'counts' a gesture.\n"
                          "0.99 means 99% sure - very strict, fewer mistakes but might\n"
                          "miss some real gestures. Lower it (e.g. 0.8) if it feels too\n"
                          "fussy; raise it if it's guessing wrong too often.",
                   wraplength=340).grid(row=r, column=3, sticky="w", padx=4)

        r += 1
        tk.Label(form, text="Send to IP or .local name:", bg=UI_BG).grid(
            row=r, column=0, sticky="e", padx=6, pady=4)
        send_to_row = tk.Frame(form, bg=UI_BG)
        send_to_row.grid(row=r, column=1, columnspan=3, sticky="w")
        self.send_to_var = tk.StringVar()
        tk.Entry(send_to_row, textvariable=self.send_to_var, width=20).pack(side="left")
        self.resolve_btn = tk.Button(send_to_row, text="Test / Resolve", command=self._on_resolve_send_to)
        self.resolve_btn.pack(side="left", padx=(4, 0))
        tk.Button(send_to_row, text="Find name?", command=self._show_find_hostname_help).pack(
            side="left", padx=(4, 0))
        self._info(send_to_row, "Only needed if you want gestures sent over Wi-Fi to ANOTHER\n"
                                 "computer (see 'Send over network' below) - this is that OTHER\n"
                                 "computer's address, not this one's. Type its IP address (e.g.\n"
                                 "192.168.1.42), OR its mDNS/Bonjour name if it has one (e.g.\n"
                                 "mylaptop.local) - it'll be looked up automatically, no need to\n"
                                 "find the IP yourself. Click 'Find name?' if you're not sure\n"
                                 "what that computer's name is, then 'Test / Resolve' to check\n"
                                 "it works before starting. Leave blank if you're only using\n"
                                 "local keystrokes on this computer.",
                   wraplength=360).pack(side="left", padx=(4, 0))
        r += 1
        self.resolve_status_var = tk.StringVar(value="")
        tk.Label(form, textvariable=self.resolve_status_var, bg=UI_BG, fg=UI_TEXT_GREY,
                 wraplength=420, justify="left").grid(
            row=r, column=1, columnspan=3, sticky="w", padx=0, pady=(0, 4))

        r += 1
        tk.Label(form, text="Saved nicknames:", bg=UI_BG).grid(
            row=r, column=0, sticky="e", padx=6, pady=4)
        nickname_row = tk.Frame(form, bg=UI_BG)
        nickname_row.grid(row=r, column=1, columnspan=3, sticky="w")
        self.nickname_var = tk.StringVar()
        self.nickname_combo = ttk.Combobox(nickname_row, textvariable=self.nickname_var,
                                            state="readonly", width=16)
        self.nickname_combo.pack(side="left")
        tk.Button(nickname_row, text="Use", command=self._on_use_nickname).pack(
            side="left", padx=(4, 0))
        tk.Button(nickname_row, text="Save current as nickname...",
                  command=self._on_save_nickname).pack(side="left", padx=(4, 0))
        tk.Button(nickname_row, text="Remove", command=self._on_remove_nickname).pack(
            side="left", padx=(4, 0))
        self._info(nickname_row,
                   "A short name doesn't resolve by itself - mDNS only knows the exact\n"
                   "name a device actually broadcasts (like 'aman-hpzbook14ug6.local',\n"
                   "not just 'aman'). This is a shortcut instead: type and resolve the\n"
                   "full name once above, then click 'Save current as nickname...' and\n"
                   "give it a short name (like 'aman'). After that, picking it here and\n"
                   "clicking 'Use' fills in the full name for you - saved for next time\n"
                   "you open the app, too.", wraplength=360).pack(side="left", padx=(4, 0))

        r += 1
        tk.Label(form, text="Send port:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.send_port_var = tk.IntVar(value=5115)
        tk.Spinbox(form, from_=1, to=65535, textvariable=self.send_port_var, width=10).grid(
            row=r, column=1, sticky="w")
        self._info(form, "The network 'door number' gestures go out through. The\n"
                          "receiving computer/program needs to be listening on this same\n"
                          "port number. 5115 is a fine default unless something else\n"
                          "tells you otherwise.", wraplength=340).grid(row=r, column=3, sticky="w", padx=4)

        r += 1
        self.use_accel_var = tk.BooleanVar(value=False)
        tk.Checkbutton(form, text="Use accelerometer (requires calibration in the Calibrate Accel tab)", bg=UI_BG,
                        variable=self.use_accel_var).grid(row=r, column=0, columnspan=2, sticky="w", padx=6, pady=4)
        self._info(form, "Turns on the second signal (arm movement) alongside EMG\n"
                          "gestures. Leave unchecked - and skip Calibrate Accel entirely -\n"
                          "if your project only needs muscle gestures.",
                   wraplength=340).grid(row=r, column=3, sticky="w", padx=4)

        # ---- output channels: network and/or local keystroke, independently ----
        out_frame = tk.LabelFrame(f, text="Output channels", bg=UI_BG)
        out_frame.pack(fill="x", padx=16, pady=(6, 16))
        tk.Label(out_frame, text="Choose either, neither, or both - toggling one never "
                                  "interrupts the other.", bg=UI_BG, fg=UI_TEXT_GREY,
                 wraplength=760, justify="left").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=6, pady=(4, 6))

        self.use_network_var = tk.BooleanVar(value=True)
        tk.Checkbutton(out_frame, text="Send over network (to the IP/port above)", bg=UI_BG,
                        variable=self.use_network_var).grid(row=1, column=0, sticky="w", padx=6, pady=(2, 2))
        self._info(out_frame, "Sends each detected gesture as a small network message to\n"
                               "the IP/port set above - useful for controlling a game or\n"
                               "program running on a different computer.",
                   wraplength=320).grid(row=1, column=2, sticky="w", padx=4)

        self.use_keystroke_var = tk.BooleanVar(value=False)
        keystroke_cb = tk.Checkbutton(out_frame, text="Send as local keystroke on this system "
                                                        "(covers both EMG gesture keys and "
                                                        "accelerometer keys below)", bg=UI_BG,
                                       wraplength=700, justify="left",
                                       variable=self.use_keystroke_var)
        keystroke_cb.grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=2)
        self._info(out_frame, "Makes your gestures act like keyboard key-presses right\n"
                               "here on this computer - e.g. a fist could press the space\n"
                               "bar. Great for controlling games or apps directly.",
                   wraplength=320).grid(row=2, column=2, sticky="w", padx=4)
        if not PYNPUT_AVAILABLE:
            keystroke_cb.config(state="disabled")
            tk.Label(out_frame,
                     text=f"(pynput unavailable: {PYNPUT_IMPORT_ERROR or 'not installed'} - "
                          f"pip install pynput)", bg=UI_BG,
                     fg="#a33333", wraplength=700, justify="left").grid(
                row=3, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))

        self.keymap_btn = tk.Button(out_frame, text="Configure EMG gesture -> key mapping...",
                                     command=self._on_configure_keymap,
                                     state=("normal" if PYNPUT_AVAILABLE else "disabled"))
        self.keymap_btn.grid(row=4, column=0, sticky="w", padx=6, pady=(6, 0))
        self._info(out_frame, "Pick which keyboard key each gesture label (like 'fist' or\n"
                               "'pinch') should press.", wraplength=280).grid(
            row=4, column=2, sticky="w", padx=4, pady=(6, 0))
        self.keymap_summary_var = tk.StringVar(value="No EMG gesture keys mapped yet.")
        tk.Label(out_frame, textvariable=self.keymap_summary_var, fg="#666666", bg=UI_BG,
                 wraplength=340, justify="left").grid(row=5, column=0, sticky="w", padx=6, pady=(0, 6))

        self.accel_keymap_btn = tk.Button(out_frame, text="Configure accelerometer -> key mapping...",
                                           command=self._on_configure_accel_keymap,
                                           state=("normal" if PYNPUT_AVAILABLE else "disabled"))
        self.accel_keymap_btn.grid(row=4, column=1, sticky="w", padx=16, pady=(6, 0))
        self.accel_keymap_summary_var = tk.StringVar(value="No accelerometer keys mapped yet.")
        tk.Label(out_frame, textvariable=self.accel_keymap_summary_var, fg="#666666", bg=UI_BG,
                 wraplength=340, justify="left").grid(row=5, column=1, sticky="w", padx=16, pady=(0, 6))
        tk.Label(out_frame, text="(only takes effect if 'Use accelerometer' above is checked "
                                  "and the Calibrate Accel tab is done)", fg="#888888", bg=UI_BG,
                 wraplength=340, justify="left").grid(
            row=6, column=1, sticky="w", padx=16, pady=(0, 6))

    # ---------------------------------------------------------------
    # Tab 6: Classify - kept deliberately simple (just Start/Stop plus big
    # live indicators) since all the configuration now lives in Settings.
    # ---------------------------------------------------------------
    def _build_classify_tab(self):
        f = self.tab_classify
        tk.Label(f, text="\U0001F3AE  Classify", bg=UI_BG, fg=UI_PRIMARY_DARK,
                 font=("TkDefaultFont", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        tk.Label(f, text="Turn on live gesture detection and watch it guess your gestures!\n"
                          "(Check the Settings tab first if you haven't set a model yet.)",
                 bg=UI_BG, fg=UI_TEXT_GREY, justify="left").pack(anchor="w", padx=16, pady=(0, 10))

        btns = tk.Frame(f, bg=UI_BG)
        btns.pack(fill="x", padx=16)
        self.start_btn = tk.Button(btns, text="\u25B6  Start", width=14, command=self._on_start_classify,
                                    state="disabled", bg=UI_PRIMARY, fg="white",
                                    font=("TkDefaultFont", 12, "bold"), relief="flat", pady=6)
        self.start_btn.pack(side="left")
        self.stop_btn = tk.Button(btns, text="\u25A0  Stop", width=14, command=self._on_stop_classify,
                                   state="disabled", bg=UI_DANGER, fg="white",
                                   font=("TkDefaultFont", 12, "bold"), relief="flat", pady=6)
        self.stop_btn.pack(side="left", padx=10)
        self._info(btns, "Start turns on live gesture detection using the model and\n"
                          "settings you set up in the Settings tab. Stop turns it off\n"
                          "again - your device stays connected, so you can Start again\n"
                          "any time without reconnecting.", wraplength=320).pack(side="left", padx=(0, 0))

        live = tk.Frame(f, bg=UI_BG)
        live.pack(fill="x", padx=16, pady=16)
        gesture_box = tk.Frame(live, bg=UI_PRIMARY_WASH, padx=20, pady=14)
        gesture_box.pack(side="left", padx=(0, 10))
        gesture_title = tk.Frame(gesture_box, bg=UI_PRIMARY_WASH)
        gesture_title.pack(anchor="w", fill="x")
        tk.Label(gesture_title, text="EMG GESTURE", bg=UI_PRIMARY_WASH, fg=UI_PRIMARY_DARK,
                 font=("TkDefaultFont", 10, "bold")).pack(side="left")
        self._info(gesture_title, "What the muscle-sensor model currently thinks you're\n"
                                   "doing. Shows '-' when nothing confident is detected.",
                   wraplength=260).pack(side="left", padx=(4, 0))
        self.gesture_var = tk.StringVar(value="-")
        self.gesture_label = tk.Label(gesture_box, textvariable=self.gesture_var, bg=UI_PRIMARY_WASH,
                                       font=("TkDefaultFont", 24, "bold"), fg=STATE_COLORS[None])
        self.gesture_label.pack(anchor="w")

        accel_box = tk.Frame(live, bg=UI_PRIMARY_WASH, padx=20, pady=14)
        accel_box.pack(side="left")
        accel_title = tk.Frame(accel_box, bg=UI_PRIMARY_WASH)
        accel_title.pack(anchor="w", fill="x")
        tk.Label(accel_title, text="ACCELEROMETER", bg=UI_PRIMARY_WASH, fg=UI_PRIMARY_DARK,
                 font=("TkDefaultFont", 10, "bold")).pack(side="left")
        self._info(accel_title, "What direction the NPG Armband's motion sensor currently thinks your\n"
                                 "arm is moving in. Stays '-' the whole time if 'Use\n"
                                 "accelerometer' is unchecked in Settings - that's normal,\n"
                                 "not an error.", wraplength=260).pack(side="left", padx=(4, 0))
        self.accel_var = tk.StringVar(value="-")
        self.accel_label = tk.Label(accel_box, textvariable=self.accel_var, bg=UI_PRIMARY_WASH,
                                     font=("TkDefaultFont", 24, "bold"), fg=STATE_COLORS[None])
        self.accel_label.pack(anchor="w")

        log_frame = tk.LabelFrame(f, text="Log", bg=UI_BG)
        log_frame.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.log_text = tk.Text(log_frame, height=12, state="disabled", wrap="none")
        self.log_text.pack(fill="both", expand=True, side="left")
        scrollbar = tk.Scrollbar(log_frame, command=self.log_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_text["yscrollcommand"] = scrollbar.set

    # ---------------------------------------------------------------
    # Tab 3: Record & Send
    # ---------------------------------------------------------------
    def _build_record_tab(self):
        f = self.tab_record
        tk.Label(f, text="\U0001F3A5  Record & Send", bg=UI_BG, fg=UI_PRIMARY_DARK,
                 font=("TkDefaultFont", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        tk.Label(f, text="Record examples of your gestures so a model can learn to\n"
                          "recognize them (used in the next tab, Train & Deploy).",
                 bg=UI_BG, fg=UI_TEXT_GREY, justify="left").pack(anchor="w", padx=16, pady=(0, 6))
        self._tip_banner(f, "\U0001F4A1 Already have a trained model file (.eim)? You can skip "
                             "this whole tab and Train & Deploy too - just load the .eim "
                             "file in Settings and go straight to Classify.").pack(
            fill="x", padx=16, pady=(0, 10))

        form = tk.LabelFrame(f, text="Recording settings (uses the device(s) connected in "
                                      "the Connect tab)", bg=UI_BG)
        form.pack(fill="x", padx=16, pady=(0, 10))

        r = 0
        tk.Label(form, text="Subject name:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.record_subject_var = tk.StringVar(value="subject1")
        tk.Entry(form, textvariable=self.record_subject_var, width=24).grid(
            row=r, column=1, sticky="w")
        self._info(form, "Whoever's wearing the sensor right now. Used to organize your\n"
                          "recordings on disk and in Edge Impulse - use the same name\n"
                          "every time for the same person.").grid(row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(form, text="Gesture name:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.record_gesture_var = tk.StringVar(value=REST_LABEL)
        gesture_combo = ttk.Combobox(
            form, textvariable=self.record_gesture_var, width=22,
            values=[REST_LABEL, "fist", "pinch", "flexion", "extension"])
        gesture_combo.grid(row=r, column=1, sticky="w")
        self._info(form, "This is the label the model will learn to predict. Pick from\n"
                          "the list, or type your own gesture name (like 'wave' or\n"
                          "'thumbs_up') - just spell it exactly the same way every time\n"
                          "you record it. ('rest' records one long hold; anything else\n"
                          "records repeated go/stop reps.)", wraplength=340).grid(
            row=r, column=2, sticky="w", padx=4)

        r += 1
        self.record_ei_upload_var = tk.BooleanVar(value=False)
        tk.Checkbutton(form, text="Also upload each clean segment to Edge Impulse (live)", bg=UI_BG,
                        variable=self.record_ei_upload_var,
                        command=self._on_toggle_record_ei).grid(
            row=r, column=0, columnspan=2, sticky="w", padx=6, pady=4)
        self._info(form, "Edge Impulse is the free website (by Edge Impulse Inc.) that\n"
                          "trains your gesture model in the cloud. Checking this sends\n"
                          "your recordings there automatically as you record, instead of\n"
                          "only saving them to this computer.", wraplength=340).grid(
            row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(form, text="Edge Impulse ingestion API key:", bg=UI_BG).grid(
            row=r, column=0, sticky="e", padx=6, pady=4)
        self.record_ei_key_var = tk.StringVar(value=os.environ.get("EI_API_KEY", ""))
        self.record_ei_key_entry = tk.Entry(form, textvariable=self.record_ei_key_var, width=34,
                                             show="*", state="disabled")
        self.record_ei_key_entry.grid(row=r, column=1, sticky="w")
        self._info(form, "A password-like code that proves these recordings belong to\n"
                          "your Edge Impulse project. Find it by logging into Edge\n"
                          "Impulse Studio, opening your project, then Dashboard > Keys.\n"
                          "It's shown as dots (*) here since it's secret - never share it.",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(form, text="Test split (0-1):", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.record_ei_split_var = tk.DoubleVar(value=EI_TEST_SPLIT)
        self.record_ei_split_spin = tk.Spinbox(
            form, from_=0.0, to=1.0, increment=0.05, textvariable=self.record_ei_split_var,
            width=8, state="disabled")
        self.record_ei_split_spin.grid(row=r, column=1, sticky="w")
        self._info(form, "What fraction of each upload goes into Edge Impulse's 'test'\n"
                          "bucket instead of 'training'. 0.2 (the default) means roughly\n"
                          "1 in 5 recordings is held back to check how well the trained\n"
                          "model does on data it's never seen.", wraplength=340).grid(
            row=r, column=2, sticky="w", padx=4)

        r += 1
        ei_link_row = tk.Frame(form, bg=UI_BG)
        ei_link_row.grid(row=r, column=0, columnspan=5, sticky="w", padx=6, pady=(6, 2))
        tk.Label(ei_link_row, text="New to Edge Impulse?", bg=UI_BG, fg=UI_TEXT_GREY).pack(side="left")
        self._link_label(ei_link_row, "Open the Edge Impulse documentation \u2197",
                          "https://docs.edgeimpulse.com/docs", bg=UI_BG).pack(side="left", padx=6)

        btns = tk.Frame(f, bg=UI_BG)
        btns.pack(fill="x", padx=16)
        self.record_start_btn = tk.Button(btns, text="Start Recording", width=16,
                                           command=self._on_start_record, state="disabled")
        self.record_start_btn.pack(side="left")
        self._info(btns, "Starts the recording sequence: a countdown beep, then hold\n"
                          "the gesture (or rest still, for 'rest'), following the on-\n"
                          "screen prompt below. Saves automatically when done.",
                   wraplength=320).pack(side="left", padx=(6, 16))
        self.record_stop_btn = tk.Button(btns, text="Stop", width=12,
                                          command=self._on_stop_record, state="disabled")
        self.record_stop_btn.pack(side="left")

        mid = tk.Frame(f, bg=UI_BG)
        mid.pack(fill="x", padx=16, pady=10)
        self.record_phase_var = tk.StringVar(value="Connect device(s) in the Connect tab first.")
        tk.Label(mid, textvariable=self.record_phase_var, bg=UI_BG,
                 font=("TkDefaultFont", 14, "bold")).pack(anchor="w")
        self.record_rep_var = tk.StringVar(value="")
        tk.Label(mid, textvariable=self.record_rep_var, fg="#1a56db", bg=UI_BG).pack(anchor="w")

        # Large on-screen GO/STOP flash, synchronized with the audio beep
        # cues (see _set_record_cue below). Exists because a quiet system
        # beep is easy to miss on camera - especially when filming a
        # monitor whose audio output may not even be routed to audible
        # speakers (very common on SBCs over HDMI) - so recording doesn't
        # depend on the room's audio setup working correctly.
        self.record_cue_var = tk.StringVar(value="")
        self.record_cue_label = tk.Label(
            f, textvariable=self.record_cue_var, bg=UI_BG, fg=UI_BG,
            font=("TkDefaultFont", 36, "bold"), pady=10)
        self.record_cue_label.pack(fill="x", padx=16)

        log_frame = tk.LabelFrame(f, text="Log", bg=UI_BG)
        log_frame.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.record_log_text = tk.Text(log_frame, height=10, state="disabled", wrap="none")
        self.record_log_text.pack(fill="both", expand=True, side="left")
        rec_scroll = tk.Scrollbar(log_frame, command=self.record_log_text.yview)
        rec_scroll.pack(side="right", fill="y")
        self.record_log_text["yscrollcommand"] = rec_scroll.set

    def _on_toggle_record_ei(self):
        state = "normal" if self.record_ei_upload_var.get() else "disabled"
        self.record_ei_key_entry.config(state=state)
        self.record_ei_split_spin.config(state=state)

    def _set_record_cue(self, text, bg, fg="white"):
        """Flashes the large on-screen GO/STOP banner in the Record tab.
        Called on the Tk main thread alongside every play_go_cue() /
        play_stop_cue() call, so the video has a clear visual cue
        regardless of whether the board's audio actually plays through
        anything - text=\"\" clears it back to invisible."""
        self.record_cue_var.set(text)
        color = bg if text else UI_BG
        text_color = fg if text else UI_BG
        self.record_cue_label.config(bg=color, fg=text_color)

    def _on_start_record(self):
        if not self.connected or not self.recorders:
            messagebox.showinfo("Not connected", "Connect device(s) in the Connect tab first.")
            return
        if self.classify_running:
            messagebox.showinfo("Busy", "Stop classification (Classify tab) before recording.")
            return
        if self.recording_running:
            return

        subject_name = self.record_subject_var.get().strip()
        gesture_name = self.record_gesture_var.get().strip()
        if not subject_name:
            messagebox.showinfo("Subject required", "Type a subject name first.")
            return
        if not gesture_name:
            messagebox.showinfo("Gesture required", "Type or pick a gesture name first.")
            return

        ei_upload = self.record_ei_upload_var.get()
        ei_api_key = self.record_ei_key_var.get().strip() or None
        if ei_upload and not ei_api_key:
            messagebox.showinfo("API key required",
                                 "Give an Edge Impulse ingestion API key, or uncheck the "
                                 "upload option.")
            return
        ei_test_split = self.record_ei_split_var.get()

        self.recording_running = True
        self.record_start_btn.config(state="disabled")
        self.record_stop_btn.config(state="normal")
        self.record_rep_var.set("")
        self._log(f"--- Recording '{gesture_name}' for subject '{subject_name}' ---", target="record")

        self._run_bg(
            self._gui_record_loop(subject_name, gesture_name, ei_upload, ei_api_key, ei_test_split),
            on_success=self._on_record_finished, on_error=self._on_record_error,
        )

    def _on_stop_record(self):
        if self.record_stop_event is not None:
            self.worker.call_soon(self.record_stop_event.set)
        self.record_stop_btn.config(state="disabled")

    async def _play_beep_safe(self, beep_fn, loop, label):
        """Runs play_go_cue()/play_stop_cue() with a hard timeout. Without
        this, an audio backend that hangs instead of raising (a known
        failure mode for sounddevice's sd.wait() on some embedded/ALSA
        setups) freezes the entire recording session forever - no
        exception, no log line, nothing to click Stop on. If it times
        out, log it once and keep going without sound rather than lock
        up the whole trial."""
        try:
            await asyncio.wait_for(loop.run_in_executor(None, beep_fn), timeout=3.0)
        except asyncio.TimeoutError:
            self._log(f"(warning) {label} beep didn't return within 3s - the audio "
                      f"backend may be hung. Continuing without sound for this beep; "
                      f"see the chat for how to fix audio on this board.", target="record")
        except Exception as e:
            self._log(f"(warning) {label} beep failed: {e} - continuing without sound.",
                      target="record")

    async def _gui_record_loop(self, subject_name, gesture_name, ei_upload, ei_api_key, ei_test_split):
        # These are read as module globals by upload_to_edge_impulse() /
        # _upload_segment_live() inside record_gesture,
        # so set them there before kicking anything off.
        ei_record.EI_UPLOAD_ENABLED = ei_upload
        ei_record.EI_API_KEY = ei_api_key
        ei_record.EI_TEST_SPLIT = ei_test_split

        subject_dir = os.path.join(OUTPUT_ROOT, subject_name)
        gesture_dir = os.path.join(subject_dir, gesture_name)
        os.makedirs(gesture_dir, exist_ok=True)
        trial_num = next_trial_number(subject_dir, gesture_name)

        # Recorders are already connected/streaming (Connect tab) and may already
        # hold data from earlier activity - clear them so this trial's
        # merge_and_save() only sees THIS recording's samples.
        for r in self.recorders:
            r.rows = []

        recorders_sorted = sorted(self.recorders, key=channel_position_sort_key)
        _warn_unknown_positions(recorders_sorted)

        loop = asyncio.get_event_loop()
        is_rest = (gesture_name == REST_LABEL)
        stop_event = asyncio.Event()
        self.record_stop_event = stop_event
        pending_uploads = []

        self._call_on_main(self.record_phase_var.set, f"Get ready: '{gesture_name}'...")
        self._log(f"trial {trial_num} - get ready...", target="record")
        for i in range(int(BEEP_COUNTDOWN_SEC), 0, -1):
            self._call_on_main(self.record_phase_var.set, f"Get ready: '{gesture_name}' ({i})")
            await asyncio.sleep(1.0)

        if is_rest:
            self._call_on_main(self.record_phase_var.set, f"Recording '{gesture_name}' - hold still...")
            self._log("BEEP - go! (stay relaxed/still)", target="record")
            self._call_on_main(self._set_record_cue, "\u25CF  GO", GESTURE_ACTIVE_COLOR)
            await self._play_beep_safe(ei_record.play_go_cue, loop, "go")
            reps = [{"go": time.time(), "stop": None}]
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=MAX_RECORD_SECONDS)
                self._log("Stopped early by user.", target="record")
            except asyncio.TimeoutError:
                self._log(f"Reached {MAX_RECORD_SECONDS}s limit - stopping automatically.", target="record")
            self._call_on_main(self._set_record_cue, "", UI_BG)
            reps[0]["stop"] = time.time()
            if ei_upload:
                pending_uploads.append(asyncio.ensure_future(_upload_segment_live(
                    loop, recorders_sorted, gesture_name, trial_num, 0,
                    reps[0]["go"], reps[0]["stop"], subject_name,
                )))
        else:
            self._call_on_main(
                self.record_phase_var.set,
                f"Recording '{gesture_name}' - single beep=go, double beep=stop/relax.")
            reps = []
            relax_gap = max(0.3, REP_INTERVAL_SEC)

            async def beep_loop():
                while not stop_event.is_set():
                    relax_wait = max(
                        0.3, relax_gap + random.uniform(-REP_INTERVAL_JITTER_SEC, REP_INTERVAL_JITTER_SEC)
                    )
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=relax_wait)
                        break
                    except asyncio.TimeoutError:
                        pass
                    if stop_event.is_set():
                        break

                    await self._play_beep_safe(ei_record.play_go_cue, loop, "go")
                    self._call_on_main(self._set_record_cue, "\u25CF  GO", GESTURE_ACTIVE_COLOR)
                    hold_sec = random.uniform(GESTURE_HOLD_MIN_SEC, GESTURE_HOLD_MAX_SEC)
                    rep = {"go": time.time(), "stop": None, "hold_sec": hold_sec}
                    reps.append(rep)
                    self._post({"type": "record_rep", "n": len(reps)})
                    self._log(f"  rep #{len(reps)} - GO (single beep)", target="record")

                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=hold_sec)
                        break
                    except asyncio.TimeoutError:
                        pass

                    await self._play_beep_safe(ei_record.play_stop_cue, loop, "stop")
                    self._call_on_main(self._set_record_cue, "\u25A0  STOP / RELAX", UI_DANGER)
                    rep["stop"] = time.time()
                    self._log(f"  rep #{len(reps)} - STOP (double beep, relax)", target="record")

                    if ei_upload:
                        seg_i = len(reps) - 1
                        pending_uploads.append(asyncio.ensure_future(_upload_segment_live(
                            loop, recorders_sorted, gesture_name, trial_num, seg_i,
                            rep["go"], rep["stop"], subject_name,
                        )))

            beeper_task = asyncio.ensure_future(beep_loop())
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=MAX_RECORD_SECONDS)
                self._log("Stopped early by user.", target="record")
            except asyncio.TimeoutError:
                self._log(f"Reached {MAX_RECORD_SECONDS}s limit - stopping automatically.", target="record")
            stop_event.set()
            await beeper_task
            self._call_on_main(self._set_record_cue, "", UI_BG)
            completed = sum(1 for rp in reps if rp["stop"] is not None)
            self._log(f"Recorded {len(reps)} rep(s) ({completed} completed, "
                       f"{len(reps) - completed} cut short).", target="record")

        # NOTE: unlike the CLI's record_gesture(), we deliberately do NOT
        # disconnect the recorders here - they're shared, persistent
        # connections owned by the Connect tab's Connect/Disconnect buttons.
        if pending_uploads:
            self._log(f"Waiting for {len(pending_uploads)} live Edge Impulse upload(s)...",
                       target="record")
            await asyncio.gather(*pending_uploads, return_exceptions=True)

        result = merge_and_save(
            gesture_dir, gesture_name, trial_num, self.recorders,
            reps=reps, mode="continuous" if is_rest else "reps", subject_name=subject_name,
        )
        if result is not None:
            index = load_dataset_index(OUTPUT_ROOT)
            register_session(index, subject_name, gesture_name, result, trial_num)
            save_dataset_index(OUTPUT_ROOT, index)
            self._log(f"Saved trial {trial_num} -> {result['csv_path']}", target="record")
            if result.get("num_segments") is not None:
                self._log(f"{result['num_segments']} usable segment(s), "
                           f"{result.get('total_valid_samples')} clean samples.", target="record")
        else:
            self._log("Nothing was captured this trial - not saved.", target="record")
        return result

    def _on_record_finished(self, _result):
        self.recording_running = False
        self.record_stop_event = None
        self.record_start_btn.config(state="normal")
        self.record_stop_btn.config(state="disabled")
        self.record_phase_var.set("Ready.")
        self._log("--- Recording finished ---", target="record")

    def _on_record_error(self, exc):
        self.recording_running = False
        self.record_stop_event = None
        self.record_start_btn.config(state="normal")
        self.record_stop_btn.config(state="disabled")
        self.record_phase_var.set("Recording failed.")
        self._log(f"ERROR: {exc}", target="record")
        messagebox.showerror("Recording error", str(exc))

    # ---------------------------------------------------------------
    # Tab 4: Train & Deploy (Edge Impulse Studio API)
    # ---------------------------------------------------------------
    def _build_train_tab(self):
        f = self.tab_train
        tk.Label(f, text="\U0001F680  Train & Deploy", bg=UI_BG, fg=UI_PRIMARY_DARK,
                 font=("TkDefaultFont", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        header_row = tk.Frame(f, bg=UI_BG)
        header_row.pack(fill="x", padx=16, pady=(0, 6))
        tk.Label(header_row, text="Uses Edge Impulse Studio - a free machine-learning website -\n"
                                   "to turn your recordings into a smart gesture-detecting model.",
                 bg=UI_BG, fg=UI_TEXT_GREY, justify="left").pack(side="left")
        self._link_label(header_row, "Edge Impulse documentation \u2197",
                          "https://docs.edgeimpulse.com/docs", bg=UI_BG).pack(side="left", padx=(12, 0))
        self._tip_banner(f, "\U0001F4A1 Already have a trained model file (.eim)? You can skip "
                             "this whole tab - just load the .eim file in Settings and go "
                             "straight to Classify.").pack(fill="x", padx=16, pady=(0, 10))

        retrain_frame = tk.LabelFrame(f, text="Retrain (train_model_trigger.py)", bg=UI_BG)
        retrain_frame.pack(fill="x", padx=16, pady=(0, 5))

        r = 0
        tk.Label(retrain_frame, text="Project ID:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.train_project_id_var = tk.StringVar()
        tk.Entry(retrain_frame, textvariable=self.train_project_id_var, width=16).grid(
            row=r, column=1, sticky="w")
        self._info(retrain_frame,
                   "The number in your Edge Impulse project's URL or Dashboard,\n"
                   "identifying which project to train.", wraplength=340).grid(
            row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(retrain_frame, text="Studio API key:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.train_api_key_var = tk.StringVar(value=os.environ.get("EI_CLASS_KEY", ""))
        tk.Entry(retrain_frame, textvariable=self.train_api_key_var, width=28, show="*").grid(
            row=r, column=1, sticky="w")
        self._info(retrain_frame,
                   "A different key from the one in Record & Send - this one can\n"
                   "trigger training jobs, found in the same Dashboard > Keys page\n"
                   "in Edge Impulse Studio. Shown as dots (*) since it's secret.",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        r += 1
        self.train_skip_features_var = tk.BooleanVar(value=False)
        tk.Checkbutton(retrain_frame, text="Skip DSP feature regeneration", bg=UI_BG,
                        variable=self.train_skip_features_var).grid(
            row=r, column=0, columnspan=2, sticky="w", padx=6, pady=4)
        self._info(retrain_frame,
                   "DSP = 'digital signal processing' - the step that turns raw\n"
                   "sensor readings into the numeric features the model actually\n"
                   "learns from. Skip regenerating it only if you haven't changed\n"
                   "your recordings since the last time you trained.",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        r += 1
        self.train_deploy_after_var = tk.BooleanVar(value=False)
        tk.Checkbutton(retrain_frame, text="Also build on-device model after training", bg=UI_BG,
                        variable=self.train_deploy_after_var).grid(
            row=r, column=0, columnspan=2, sticky="w", padx=6, pady=4)
        self._info(retrain_frame,
                   "Automatically does the Download Model step below right after\n"
                   "training finishes, so you don't have to click it separately.",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(retrain_frame, text="Training cycles (blank=default):", bg=UI_BG).grid(
            row=r, column=0, sticky="e", padx=6, pady=4)
        self.train_cycles_var = tk.StringVar()
        tk.Entry(retrain_frame, textvariable=self.train_cycles_var, width=10).grid(
            row=r, column=1, sticky="w")
        self._info(retrain_frame,
                   "Advanced, optional setting for how long the model trains.\n"
                   "Leave blank to use Edge Impulse's sensible default - only\n"
                   "change this if you (or a mentor) already know what it does.",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(retrain_frame, text="Learning rate (blank=default):", bg=UI_BG).grid(
            row=r, column=0, sticky="e", padx=6, pady=4)
        self.train_lr_var = tk.StringVar()
        tk.Entry(retrain_frame, textvariable=self.train_lr_var, width=10).grid(
            row=r, column=1, sticky="w")
        self._info(retrain_frame,
                   "Advanced, optional setting for how fast the model learns.\n"
                   "Leave blank to use Edge Impulse's sensible default - only\n"
                   "change this if you (or a mentor) already know what it does.",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        r += 1
        self.train_retrain_btn = tk.Button(retrain_frame, text="Trigger Retrain",
                                            command=self._on_trigger_retrain)
        self.train_retrain_btn.grid(row=r, column=0, columnspan=2, sticky="w", padx=6, pady=8)
        self._info(retrain_frame,
                   "Starts training in the cloud using everything you've recorded\n"
                   "so far. Watch the Log box below for progress - this can take\n"
                   "anywhere from under a minute to several minutes.",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        dl_frame = tk.LabelFrame(f, text="Download current model (download_model.py)", bg=UI_BG)
        dl_frame.pack(fill="x", padx=16, pady=5)

        r = 0
        tk.Label(dl_frame, text="Deploy type:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.dl_type_var = tk.StringVar(value="runner-linux-aarch64")
        ttk.Combobox(dl_frame, textvariable=self.dl_type_var, width=22, state="readonly", values=[
            "runner-linux-aarch64", "runner-linux-x86_64", "runner-linux-armv7", "zip",
        ]).grid(row=r, column=1, sticky="w")
        self._info(dl_frame,
                   "What kind of file to download. Pick 'runner-linux-aarch64' for\n"
                   "the Uno Q (that's its CPU type) - only change this if you're\n"
                   "running the model on a different computer.",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(dl_frame, text="Engine:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.dl_engine_var = tk.StringVar(value="tflite")
        ttk.Combobox(dl_frame, textvariable=self.dl_engine_var, width=12, state="readonly",
                     values=["tflite", "tflite-eon"]).grid(row=r, column=1, sticky="w")
        self._info(dl_frame, "Which format the model's math runs in. 'tflite' is the\n"
                              "normal, safe default.", wraplength=340).grid(
            row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(dl_frame, text="Model type:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.dl_model_type_var = tk.StringVar(value="(project default)")
        ttk.Combobox(dl_frame, textvariable=self.dl_model_type_var, width=22, state="readonly",
                     values=["(project default)", "int8", "float32", "akida"]).grid(
            row=r, column=1, sticky="w")
        self._info(dl_frame,
                   "Leave as '(project default)' unless you know you need a\n"
                   "specific number format - int8 is smaller/faster, float32 is\n"
                   "usually a bit more accurate.", wraplength=340).grid(
            row=r, column=2, sticky="w", padx=4)

        r += 1
        tk.Label(dl_frame, text="Save to folder:", bg=UI_BG).grid(row=r, column=0, sticky="e", padx=6, pady=4)
        self.dl_out_dir_var = tk.StringVar(value="downloaded_model")
        tk.Entry(dl_frame, textvariable=self.dl_out_dir_var, width=22).grid(row=r, column=1, sticky="w")
        tk.Button(dl_frame, text="Browse...", command=self._on_browse_download_dir).grid(
            row=r, column=2, padx=6, sticky="w")
        self._info(dl_frame,
                   "Where the downloaded .eim model file goes on this computer.\n"
                   "Remember this folder - you'll pick the .eim file from here in\n"
                   "the Settings tab.", wraplength=320).grid(row=r, column=3, sticky="w", padx=4)

        r += 1
        self.train_download_btn = tk.Button(dl_frame, text="Download Model",
                                             command=self._on_trigger_download)
        self.train_download_btn.grid(row=r, column=0, columnspan=2, sticky="w", padx=6, pady=8)
        self._info(dl_frame,
                   "Builds and downloads the project's current trained model as a\n"
                   "ready-to-run .eim file. Do this after training finishes (or\n"
                   "check 'Also build on-device model' above to do it automatically).",
                   wraplength=340).grid(row=r, column=2, sticky="w", padx=4)

        log_frame = tk.LabelFrame(f, text="Log", bg=UI_BG)
        log_frame.pack(fill="both", expand=True, padx=16, pady=(5, 16))
        self.train_log_text = tk.Text(log_frame, height=12, state="disabled", wrap="none")
        self.train_log_text.pack(fill="both", expand=True, side="left")
        train_scroll = tk.Scrollbar(log_frame, command=self.train_log_text.yview)
        train_scroll.pack(side="right", fill="y")
        self.train_log_text["yscrollcommand"] = train_scroll.set

    def _on_browse_download_dir(self):
        path = filedialog.askdirectory(title="Choose folder to save the downloaded model into")
        if path:
            self.dl_out_dir_var.set(path)

    def _poll_studio_job(self, base_url, project_id, job_id, api_key, label, poll_interval=3):
        """GUI-logging equivalent of train_model_trigger.poll_job() /
        download_model.poll_job() - same Studio API calls, but routes
        progress lines to the Train tab's log box instead of print()."""
        status_url = f"{base_url}/{project_id}/jobs/{job_id}/status"
        stdout_url = f"{base_url}/{project_id}/jobs/{job_id}/stdout"
        printed = 0
        self._log(f"[{label}] job started (id={job_id}) - waiting for it to finish...", target="train")
        while True:
            try:
                resp = ei_train.requests.get(stdout_url, headers=ei_train._headers(api_key), timeout=30)
                body = resp.json()
                if body.get("success"):
                    lines = [x["data"] for x in reversed(body.get("stdout", []))]
                    for line in lines[printed:]:
                        self._log(f"  [{label}] {line}", target="train")
                    printed = len(lines)
            except Exception:
                pass

            resp = ei_train.requests.get(status_url, headers=ei_train._headers(api_key), timeout=30)
            body = ei_train._check(resp, f"Polling {label} status")
            job = body.get("job", {})
            if job.get("finished"):
                if job.get("finishedSuccessful", True) is False:
                    raise RuntimeError(f"[{label}] job {job_id} finished with an error - see log above.")
                self._log(f"[{label}] finished successfully.", target="train")
                return job
            time.sleep(poll_interval)

    def _do_retrain(self, project_id, api_key, skip_features, cycles, lr, deploy_after):
        self._log("Looking up learn/DSP block ids from the impulse...", target="train")
        learn_id = ei_train.get_default_learn_id(project_id, api_key)
        self._log(f"  Using learn block ID {learn_id}.", target="train")

        if not skip_features:
            dsp_ids = ei_train.get_default_dsp_id(project_id, api_key)
            self._log(f"  Using DSP block ID(s) {dsp_ids}.", target="train")
            for dsp_id in dsp_ids:
                job_id = ei_train.start_job(
                    f"{ei_train.STUDIO_BASE}/{project_id}/jobs/generate-features",
                    api_key, payload={"dspId": dsp_id})
                self._poll_studio_job(ei_train.STUDIO_BASE, project_id, job_id, api_key,
                                       label="generate-features")
        else:
            self._log("Skipping DSP feature regeneration.", target="train")

        payload = ei_train.get_current_keras_config(project_id, learn_id, api_key)
        if cycles is not None:
            payload["trainingCycles"] = cycles
        if lr is not None:
            payload["learningRate"] = lr
        job_id = ei_train.start_job(
            f"{ei_train.STUDIO_BASE}/{project_id}/jobs/train/keras/{learn_id}",
            api_key, payload=payload)
        self._poll_studio_job(ei_train.STUDIO_BASE, project_id, job_id, api_key, label="train-keras")

        if deploy_after:
            job_id = ei_train.start_job(
                f"{ei_train.STUDIO_BASE}/{project_id}/jobs/build-ondevice-model",
                api_key, payload={"engine": "tflite-eon"})
            self._poll_studio_job(ei_train.STUDIO_BASE, project_id, job_id, api_key, label="build-model")

        self._log("Retrain complete - the new model is now live in your project.", target="train")

    def _on_trigger_retrain(self):
        project_id_str = self.train_project_id_var.get().strip()
        api_key = self.train_api_key_var.get().strip()
        if not project_id_str.isdigit():
            messagebox.showinfo("Project ID required", "Enter your numeric Edge Impulse project ID.")
            return
        if not api_key:
            messagebox.showinfo("API key required", "Enter your Studio API key (EI_CLASS_KEY).")
            return
        project_id = int(project_id_str)

        cycles_str = self.train_cycles_var.get().strip()
        lr_str = self.train_lr_var.get().strip()
        try:
            cycles = int(cycles_str) if cycles_str else None
            lr = float(lr_str) if lr_str else None
        except ValueError:
            messagebox.showerror("Invalid value", "Training cycles must be an integer and "
                                                    "learning rate a number.")
            return

        skip_features = self.train_skip_features_var.get()
        deploy_after = self.train_deploy_after_var.get()

        self.train_retrain_btn.config(state="disabled")
        self._log(f"--- Triggering retrain for project {project_id} ---", target="train")

        async def run():
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None, self._do_retrain, project_id, api_key, skip_features, cycles, lr, deploy_after)

        self._run_bg(run(), on_success=self._on_retrain_done, on_error=self._on_retrain_error)

    def _on_retrain_done(self, _result):
        self.train_retrain_btn.config(state="normal")

    def _on_retrain_error(self, exc):
        self.train_retrain_btn.config(state="normal")
        self._log(f"ERROR: {exc}", target="train")
        messagebox.showerror("Retrain error", str(exc))

    def _do_download(self, project_id, api_key, deploy_type, engine, model_type, out_dir):
        self._log(f"Building '{deploy_type}' (engine={engine}"
                   f"{', modelType=' + model_type if model_type else ''})...", target="train")
        job_id = ei_download.trigger_build(project_id, api_key, deploy_type, engine, model_type)
        self._poll_studio_job(ei_download.STUDIO_BASE, project_id, job_id, api_key, label="build")

        self._log("Downloading build artefact...", target="train")
        out_path = ei_download.download_build(project_id, api_key, deploy_type, engine, model_type, out_dir)
        self._log(f"Saved model -> {out_path}", target="train")
        return out_path

    def _on_trigger_download(self):
        project_id_str = self.train_project_id_var.get().strip()
        api_key = self.train_api_key_var.get().strip()
        if not project_id_str.isdigit():
            messagebox.showinfo("Project ID required", "Enter your numeric Edge Impulse project ID.")
            return
        if not api_key:
            messagebox.showinfo("API key required", "Enter your Studio API key (EI_CLASS_KEY).")
            return
        project_id = int(project_id_str)

        deploy_type = self.dl_type_var.get()
        engine = self.dl_engine_var.get()
        model_type_sel = self.dl_model_type_var.get()
        model_type = None if model_type_sel == "(project default)" else model_type_sel
        out_dir = self.dl_out_dir_var.get().strip() or "downloaded_model"

        self.train_download_btn.config(state="disabled")
        self._log(f"--- Downloading model for project {project_id} ---", target="train")

        async def run():
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None, self._do_download, project_id, api_key, deploy_type, engine, model_type, out_dir)

        self._run_bg(run(), on_success=self._on_download_done, on_error=self._on_download_error)

    def _on_download_done(self, _result):
        self.train_download_btn.config(state="normal")

    def _on_download_error(self, exc):
        self.train_download_btn.config(state="normal")
        self._log(f"ERROR: {exc}", target="train")
        messagebox.showerror("Download error", str(exc))

    # ---------------------------------------------------------------
    # Cross-thread messaging
    # ---------------------------------------------------------------
    def _post(self, msg):
        self.msg_queue.put(msg)

    def _call_on_main(self, fn, *args, **kwargs):
        self._post({"type": "_call", "fn": fn, "args": args, "kwargs": kwargs})

    def _log(self, text, target="classify"):
        self._post({"type": "log", "target": target, "text": text})

    def _run_bg(self, coro, on_success=None, on_error=None):
        """Schedule coro on the worker loop; deliver its result/exception
        back on the Tk thread via the message queue instead of a raw
        Future callback (which would fire on the worker thread)."""
        async def wrapper():
            try:
                result = await coro
            except Exception as e:
                self._call_on_main(on_error or self._default_error, e)
            else:
                if on_success:
                    self._call_on_main(on_success, result)
        self.worker.run_coro(wrapper())

    def _default_error(self, exc):
        self._log(f"ERROR: {exc}")
        messagebox.showerror("Error", str(exc))

    def _poll_queue(self):
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                self._dispatch(msg)
        except queue.Empty:
            pass
        self.root.after(50, self._poll_queue)

    def _dispatch(self, msg):
        t = msg["type"]
        if t == "_call":
            msg["fn"](*msg.get("args", ()), **msg.get("kwargs", {}))
        elif t == "log":
            widget = self._log_widgets.get(msg.get("target", "classify"), self.log_text)
            widget.config(state="normal")
            widget.insert("end", msg["text"] + "\n")
            widget.see("end")
            widget.config(state="disabled")
        elif t == "gesture_state":
            state = msg["state"]
            self.gesture_var.set(f"Gesture: {state}")
            color = GESTURE_ACTIVE_COLOR if state not in (None, "rest", "uncertain") else STATE_COLORS.get(state, "#888888")
            self.gesture_label.config(fg=color)
        elif t == "accel_state":
            state = msg["state"]
            self.accel_var.set(f"Accel: {state}")
            color = ACCEL_ACTIVE_COLOR if state in ("accelA", "accelB") else STATE_COLORS.get(state, "#888888")
            self.accel_label.config(fg=color)
        elif t == "calib_status":
            self.calib_phase_var.set(msg["text"])
            self.calib_progress["value"] = 0
        elif t == "calib_progress":
            self.calib_progress["value"] = msg["frac"] * 100
        elif t == "calib_captured":
            vec = msg["vec"]
            self.calib_result_labels[msg["phase"]].set(f"({vec[0]:.0f}, {vec[1]:.0f}, {vec[2]:.0f})")
        elif t == "record_rep":
            self.record_rep_var.set(f"rep #{msg['n']}")

    # ---------------------------------------------------------------
    # Tab 1: Connect
    # ---------------------------------------------------------------
    def _on_scan(self):
        self.scan_status_var.set("Scanning (6s)...")
        self._run_bg(discover_devices(), on_success=self._on_devices_found)

    def _on_devices_found(self, devices):
        self.found_devices = devices
        self.found_listbox.delete(0, "end")
        for d in devices:
            self.found_listbox.insert("end", f"{d.name}  -  {d.address}")
        self.scan_status_var.set(f"Found {len(devices)} device(s).")

    def _on_add_device(self):
        sel = self.found_listbox.curselection()
        if not sel:
            messagebox.showinfo("Pick a device", "Select a device in the list first.")
            return
        ble_device = self.found_devices[sel[0]]
        dlg = AddDeviceDialog(self.root, ble_device)
        self.root.wait_window(dlg)
        if dlg.result is None:
            return
        self.connect_list.append({
            "ble_device": ble_device,
            "channels": dlg.result["channels"],
            "position": dlg.result["position"],
        })
        self._refresh_connect_tree()

    def _on_remove_device(self):
        sel = self.connect_tree.selection()
        if not sel:
            return
        idx = self.connect_tree.index(sel[0])
        del self.connect_list[idx]
        self._refresh_connect_tree()

    def _on_move_device(self, delta):
        sel = self.connect_tree.selection()
        if not sel:
            return
        idx = self.connect_tree.index(sel[0])
        new_idx = idx + delta
        if 0 <= new_idx < len(self.connect_list):
            self.connect_list[idx], self.connect_list[new_idx] = self.connect_list[new_idx], self.connect_list[idx]
            self._refresh_connect_tree()

    def _refresh_connect_tree(self):
        self.connect_tree.delete(*self.connect_tree.get_children())
        # Live status per planned slot: match connect_list entries against
        # currently-connected recorders by position, so a device that
        # dropped shows up clearly as "Disconnected" instead of just
        # silently vanishing with no explanation.
        connected_positions = {r.position for r in self.recorders}
        for i, item in enumerate(self.connect_list):
            status = "Connected" if item["position"] in connected_positions else (
                "Disconnected" if self.connected else "Not yet connected")
            tag = "status_ok" if status == "Connected" else (
                "status_bad" if status == "Disconnected" else "status_pending")
            self.connect_tree.insert("", "end", values=(
                f"dev{i + 1}", item["ble_device"].name, item["channels"],
                item["position"], status), tags=(tag,))
        self.connect_tree.tag_configure("status_ok", foreground=UI_PRIMARY_DARK)
        self.connect_tree.tag_configure("status_bad", foreground=UI_DANGER)
        self.connect_tree.tag_configure("status_pending", foreground="#888888")
        self.connect_btn.config(state=("normal" if self.connect_list and not self.connected else "disabled"))

    def _on_connect(self):
        if not self.connect_list:
            return
        self.connect_btn.config(state="disabled")
        self.status_var.set("Connecting...")

        # Reuse any device that's already connected and healthy (e.g. only
        # one of two dropped) instead of blindly reconnecting everything.
        # Calling .connect() again on a device that's already connected at
        # the BLE layer can hang indefinitely waiting on a stale handle -
        # that's what was causing "stuck on Connecting..." until the OTHER
        # device was also manually disconnected.
        healthy_by_position = {
            r.position: r for r in self.recorders if not self._recorder_seems_disconnected(r)
        }

        recorders = []
        to_connect = []
        for i, item in enumerate(self.connect_list):
            existing = healthy_by_position.get(item["position"])
            if existing is not None:
                recorders.append(existing)
            else:
                r = DeviceRecorder(item["ble_device"], out_path=None, channels=item["channels"],
                                    role=f"dev{i + 1}", position=item["position"])
                recorders.append(r)
                to_connect.append(r)

        async def connect_all():
            # Sequential - BlueZ can't handle concurrent Connect() calls.
            for r in to_connect:
                self._log(f"Connecting to {r.role} [{r.name}] position={r.position}...")
                await r.connect()
            if to_connect:
                await asyncio.gather(*(r.start_streaming() for r in to_connect))
            return recorders

        self._run_bg(connect_all(), on_success=self._on_connected, on_error=self._on_connect_error)

    def _on_connected(self, recorders):
        self.recorders = recorders
        self.connected = True
        self.status_var.set(f"Connected - {len(recorders)} device(s) streaming.")
        self.disconnect_btn.config(state="normal")
        self.start_btn.config(state="normal")
        self.accel_device_combo["values"] = [f"{r.role} [{r.name}] position={r.position}" for r in recorders]
        if recorders:
            self.accel_device_combo.current(0)
        self.calibrate_btn.config(state="normal")
        self.record_start_btn.config(state="normal")
        self.record_phase_var.set("Ready.")
        self._log("All devices connected and streaming.")
        self._recorder_last_seen = {}
        self._install_disconnect_watchers()
        self._refresh_connect_tree()

    def _on_connect_error(self, exc):
        self.connect_btn.config(state="normal")
        self.status_var.set("Connect failed.")
        self._default_error(exc)

    def _on_disconnect(self):
        if not self.connected:
            return
        if self.classify_running:
            messagebox.showinfo("Still running", "Stop classification first.")
            return
        if self.recording_running:
            messagebox.showinfo("Still running", "Stop recording (Record & Send tab) first.")
            return
        recorders = self.recorders

        async def disconnect_all():
            await asyncio.gather(*(r.stop_and_disconnect() for r in recorders))

        self._run_bg(disconnect_all(), on_success=lambda _: self._on_disconnected())

    def _on_disconnected(self):
        self.connected = False
        self.recorders = []
        self.accel_recorder = None
        self.accel_calibration = None
        self._accel_streaming_started = set()
        self._recorder_last_seen = {}
        self.status_var.set("Disconnected.")
        self.disconnect_btn.config(state="disabled")
        self.start_btn.config(state="disabled")
        self.calibrate_btn.config(state="disabled")
        self.record_start_btn.config(state="disabled")
        self.record_phase_var.set("Connect device(s) in the Connect tab first.")
        self._refresh_connect_tree()
        self._log("Disconnected.")

    # ---------------------------------------------------------------
    # Unexpected-disconnect watchdog. We don't have
    # record_gesture.py's DeviceRecorder source in
    # front of us, so this is deliberately layered: try to hook bleak's
    # real disconnect callback where possible (instant, accurate), and
    # always also run a slower polling heuristic as a safety net for
    # whatever that hook misses.
    # ---------------------------------------------------------------
    def _install_disconnect_watchers(self):
        """Best-effort: if a recorder exposes its underlying BleakClient
        as `.client` (a common pattern), wire up bleak's own disconnect
        callback so we notice the instant it happens instead of waiting
        for the next watchdog poll."""
        for r in self.recorders:
            client = getattr(r, "client", None)
            if client is None:
                continue
            try:
                if hasattr(client, "set_disconnected_callback"):
                    client.set_disconnected_callback(
                        lambda _client, rec=r: self._call_on_main(self._on_recorder_disconnected, rec))
            except Exception:
                pass  # fine - the polling watchdog below still catches it

    def _recorder_seems_disconnected(self, r):
        """Best-effort connectivity check with no assumptions about
        DeviceRecorder's exact API: try a couple of common attribute
        names first (accurate, instant), and fall back to a staleness
        heuristic (a streaming device should never go quiet for long)."""
        for attr in ("is_connected", "connected"):
            val = getattr(r, attr, None)
            if callable(val):
                try:
                    val = val()
                except Exception:
                    val = None
            if isinstance(val, bool):
                return not val

        client = getattr(r, "client", None)
        if client is not None and hasattr(client, "is_connected"):
            try:
                val = client.is_connected
                if callable(val):
                    val = val()
                if isinstance(val, bool):
                    return not val
            except Exception:
                pass

        # Heuristic fallback: a connected, streaming device should be
        # appending new rows continuously. Total silence for several
        # seconds almost always means the link dropped rather than the
        # student just holding still (holding still still produces
        # samples - just unchanging ones - so the row COUNT still grows).
        rows = getattr(r, "rows", None)
        if rows is None:
            return False
        now = time.monotonic()
        n = len(rows)
        last = self._recorder_last_seen.get(id(r))
        if last is None or last[0] != n:
            self._recorder_last_seen[id(r)] = (n, now)
            return False
        return (now - last[1]) > 6.0

    def _watchdog_tick(self):
        if self.connected:
            for r in list(self.recorders):
                if self._recorder_seems_disconnected(r):
                    self._on_recorder_disconnected(r)
                    break  # state just changed under us - stop this pass
        self.root.after(1500, self._watchdog_tick)

    def _on_recorder_disconnected(self, r):
        """Called either from bleak's own disconnect callback (instant)
        or from the polling watchdog (within ~1.5-6s). Only tears down
        the ONE device that actually dropped - with multiple devices
        connected, the others keep running untouched, and the dropped
        one visibly disappears from 'Connected' status in the Connect
        tab's table instead of the whole session silently freezing until
        someone notices and disconnects everything by hand."""
        if not self.connected or r not in self.recorders:
            return  # already handled
        name = getattr(r, "position", None) or getattr(r, "role", None) or getattr(r, "name", None) or "A device"

        self.recorders = [x for x in self.recorders if x is not r]
        self._accel_streaming_started.discard(id(r))
        self._recorder_last_seen.pop(id(r), None)
        if self.accel_recorder is r:
            self.accel_recorder = None
            self.accel_calibration = None

        remaining = len(self.recorders)

        # Any in-progress multi-device recording/classification is now
        # working with an incomplete device set - stop it either way.
        if self.classify_running and self.classify_stop_event is not None:
            self.worker.call_soon(self.classify_stop_event.set)
        if self.recording_running and self.record_stop_event is not None:
            self.worker.call_soon(self.record_stop_event.set)

        if remaining == 0:
            # Nothing left connected - same full teardown as a manual
            # Disconnect click.
            msg = f"\u26A0 {name} disconnected unexpectedly! Go to the Connect tab and reconnect."
            self._log(msg)
            self.status_var.set(msg)
            self._on_disconnected()
            messagebox.showwarning(
                "Device disconnected",
                f"{name} disconnected unexpectedly (maybe out of range, or its "
                f"battery died). Any running recording or classification has been "
                f"stopped.\n\nGo to the Connect tab to reconnect it.")
            return

        # Partial disconnect: keep the app 'connected' with whichever
        # devices are still healthy, and update everything that shows a
        # device list so the drop is obvious at a glance.
        msg = f"\u26A0 {name} disconnected. {remaining} device(s) still connected."
        self._log(msg)
        self.status_var.set(msg)
        self.accel_device_combo["values"] = [
            f"{x.role} [{x.name}] position={x.position}" for x in self.recorders]
        if self.recorders:
            self.accel_device_combo.current(0)
        else:
            self.accel_device_var.set("")
        self.connect_btn.config(state="normal")  # let them reconnect just the dropped one
        self._refresh_connect_tree()
        messagebox.showwarning(
            "Device disconnected",
            f"{name} disconnected unexpectedly (maybe out of range, or its "
            f"battery died). Any running recording or classification has been "
            f"stopped.\n\n{remaining} other device(s) are still connected and "
            f"untouched.\n\nGo to the Connect tab and click 'Connect & Start "
            f"Streaming' to reconnect just {name} - the still-connected "
            f"device(s) won't be disturbed.")

    # ---------------------------------------------------------------
    # Tab 2: Calibrate Accel
    # ---------------------------------------------------------------
    def _on_calibrate(self):
        if not self.recorders:
            return
        idx = self.accel_device_combo.current()
        if idx < 0:
            messagebox.showinfo("Pick a device", "Choose which device is the accelerometer first.")
            return
        recorder = self.recorders[idx]
        axis_key = self.axis_var.get()
        self.calibrate_btn.config(state="disabled")
        for var in self.calib_result_labels.values():
            var.set("-")
        self.calib_threshold_var.set("")

        async def calibrate():
            # Fix for "redoing calibration gives 'no stream available'":
            # start_accel_streaming() subscribes to the device's BLE
            # notifications. Calling it a second time on the same
            # recorder (e.g. clicking 'Start calibration' again to redo
            # it) was re-subscribing to a stream that's already open,
            # which is what the error came from. Track per-recorder
            # (by object identity - a fresh Connect always makes fresh
            # DeviceRecorder objects, so this can't go stale) whether
            # we've already started it, and skip the repeat call.
            if id(recorder) not in self._accel_streaming_started:
                try:
                    await recorder.start_accel_streaming()
                    self._accel_streaming_started.add(id(recorder))
                except Exception as e:
                    # Streaming may already be active for a reason we
                    # can't see from here (this file doesn't own
                    # DeviceRecorder's internals) - don't hard-fail a
                    # recalibration over it, just note it and continue;
                    # the phase loop below will surface a clear error of
                    # its own if samples genuinely aren't arriving.
                    self._log(f"(accel streaming was already active, continuing: {e})")
                    self._accel_streaming_started.add(id(recorder))
            vectors = {}
            for phase in ACCEL_PHASES:
                self._call_on_main(self.calib_phase_var.set,
                                    f"Get ready: {ACCEL_PHASE_PROMPTS[phase]}")
                self._call_on_main(lambda: self.calib_progress.config(value=0))
                move_steps = max(1, int(ACCEL_MOVE_SECONDS / 0.1))
                for i in range(move_steps):
                    await asyncio.sleep(0.1)
                    self._post({"type": "calib_progress", "frac": (i + 1) / move_steps})

                start_len = len(recorder.accel_rows)
                self._call_on_main(self.calib_phase_var.set, f"Recording {phase} - hold still...")
                self._post({"type": "calib_progress", "frac": 0})
                hold_steps = max(1, int(ACCEL_HOLD_SECONDS / 0.1))
                for i in range(hold_steps):
                    await asyncio.sleep(0.1)
                    self._post({"type": "calib_progress", "frac": (i + 1) / hold_steps})

                samples = recorder.accel_rows[start_len:]
                if not samples:
                    raise RuntimeError(
                        f"No accel samples captured during '{phase}' - is streaming actually running?")
                settle_cut = None
                for i, s in enumerate(samples):
                    if s[0] - samples[0][0] >= ACCEL_SETTLE_SECONDS:
                        settle_cut = i
                        break
                clean = samples[settle_cut:] if settle_cut is not None else samples
                vec = _accel_mean_vec(clean)
                vectors[phase] = vec
                self._post({"type": "calib_captured", "phase": phase, "vec": vec, "axis_key": axis_key})

            calibration = compute_axis_calibration(vectors, axis_key)
            return calibration, recorder

        self._run_bg(calibrate(), on_success=self._on_calibrated, on_error=self._on_calibrate_error)

    def _on_calibrated(self, result):
        calibration, recorder = result
        self.accel_calibration = calibration
        self.accel_recorder = recorder
        self.calib_phase_var.set(
            f"Calibration complete ({AXIS_CHOICES[calibration['axis_key']]['label']}).")
        self.calib_progress["value"] = 100
        self.calib_threshold_var.set(
            f"{calibration['upper_label']} fires above {calibration['upper_threshold']:.0f}   |   "
            f"{calibration['lower_label']} fires below {calibration['lower_threshold']:.0f}   |   "
            f"rest was {calibration['rest_value']:.0f}"
        )
        self.calibrate_btn.config(state="normal")
        self._log(f"Accel calibration complete: {self.calib_threshold_var.get()}")

    def _on_calibrate_error(self, exc):
        self.calibrate_btn.config(state="normal")
        self.calib_phase_var.set("Calibration failed.")
        self._default_error(exc)

    # ---------------------------------------------------------------
    # Tab 6: Classify
    # ---------------------------------------------------------------
    def _on_browse_model(self):
        path = filedialog.askopenfilename(title="Choose model file",
                                           filetypes=[(".eim model", "*.eim"), ("All files", "*.*")])
        if path:
            self.model_path_var.set(path)

    def _show_find_hostname_help(self):
        win = tk.Toplevel(self.root)
        win.title("Finding a computer's name")
        win.configure(bg=UI_BG)
        tk.Label(win, text="\U0001F4E1  Finding the OTHER computer's name", bg=UI_BG,
                 fg=UI_PRIMARY_DARK, font=("TkDefaultFont", 15, "bold")).pack(
            anchor="w", padx=16, pady=(16, 4))
        tk.Label(win, text="The name you type in 'Send to IP or .local name' belongs to\n"
                            "the OTHER computer - the one that will receive your gestures\n"
                            "(e.g. the laptop running a game). Here's how to find it, on\n"
                            "whichever computer that is:",
                 bg=UI_BG, fg=UI_TEXT_GREY, justify="left", wraplength=460).pack(
            anchor="w", padx=16, pady=(0, 10))

        sections = [
            ("Windows",
             "Open Command Prompt and type: hostname\n"
             "Your device's mDNS name is that, plus '.local'\n"
             "(e.g. DESKTOP-ABC123.local).\n"
             "Note: Windows doesn't always broadcast this by itself - if\n"
             "'Test / Resolve' can't find it, install 'Bonjour Print\n"
             "Services for Windows' (free, from Apple) or iTunes (which\n"
             "includes it), then try again."),
            ("macOS",
             "Go to System Settings > General > Sharing.\n"
             "The exact name to use (ending in .local) is shown right\n"
             "there under 'Computer Name' - no extra software needed."),
            ("Linux (including another Uno Q or similar board)",
             "Open a terminal and type: hostname\n"
             "Your device's mDNS name is that, plus '.local'.\n"
             "This works automatically if 'avahi-daemon' is running,\n"
             "which it usually is by default."),
        ]
        for title, body in sections:
            block = tk.Frame(win, bg=UI_BG)
            block.pack(fill="x", padx=16, pady=(0, 10))
            tk.Label(block, text=title, bg=UI_BG, fg=UI_PRIMARY_DARK,
                     font=("TkDefaultFont", 12, "bold"), anchor="w").pack(fill="x")
            tk.Label(block, text=body, bg=UI_BG, fg="#333333", justify="left",
                     font=("TkDefaultFont", 11), anchor="w", wraplength=460).pack(fill="x")

        tk.Label(win, text="Not sure it's right? Just type your guess into the field and "
                            "click 'Test / Resolve' - it'll tell you right away whether it "
                            "worked, no need to get it perfect first try. If it never "
                            "resolves, you can always type that computer's plain IP address "
                            "instead (found via ipconfig on Windows or ifconfig/ip addr on "
                            "Mac/Linux).",
                 bg=UI_BG, fg=UI_TEXT_GREY, justify="left", wraplength=460).pack(
            anchor="w", padx=16, pady=(0, 10))

        tk.Button(win, text="Got it!", command=win.destroy, bg=UI_PRIMARY, fg="white",
                  font=("TkDefaultFont", 12, "bold"), relief="flat", padx=16, pady=6).pack(pady=(0, 16))
        win.update_idletasks()
        win.minsize(win.winfo_width(), win.winfo_height())

    def _refresh_nickname_combo(self):
        names = sorted(self.device_nicknames.keys())
        self.nickname_combo["values"] = names
        if names and self.nickname_var.get() not in names:
            self.nickname_var.set(names[0])
        elif not names:
            self.nickname_var.set("")

    def _on_use_nickname(self):
        nickname = self.nickname_var.get().strip()
        if not nickname:
            messagebox.showinfo("No nickname selected", "Pick a saved nickname from the list first.")
            return
        target = self.device_nicknames.get(nickname)
        if target is None:
            messagebox.showinfo("Not found", f"'{nickname}' isn't saved anymore.")
            self._refresh_nickname_combo()
            return
        self.send_to_var.set(target)
        self.resolve_status_var.set(f"Filled in '{target}' from the '{nickname}' nickname. "
                                    f"Click 'Test / Resolve' to check it.")

    def _on_save_nickname(self):
        current = self.send_to_var.get().strip()
        if not current:
            messagebox.showinfo("Nothing to save",
                                 "Type the full IP address or .local name in the field "
                                 "above first, then save it under a short nickname.")
            return
        nickname = simpledialog.askstring(
            "Save as nickname",
            f"Save '{current}' under what short nickname?\n"
            f"(e.g. 'aman' instead of typing the full name every time)",
            parent=self.root)
        if not nickname:
            return
        nickname = nickname.strip()
        if not nickname:
            return
        self.device_nicknames[nickname] = current
        self._refresh_nickname_combo()
        self.nickname_var.set(nickname)
        self._log(f"Saved nickname '{nickname}' -> '{current}'.")
        self._save_settings()

    def _on_remove_nickname(self):
        nickname = self.nickname_var.get().strip()
        if not nickname or nickname not in self.device_nicknames:
            messagebox.showinfo("No nickname selected", "Pick a saved nickname from the list first.")
            return
        del self.device_nicknames[nickname]
        self._refresh_nickname_combo()
        self._log(f"Removed nickname '{nickname}'.")
        self._save_settings()

    def _apply_nickname(self, target: str) -> str:
        """If `target` matches a saved nickname (case-insensitive), swap
        in what it's saved as (the full .local name or IP) instead. Lets
        someone type just 'aman' directly into the Send-to field and have
        it work, without needing to use the dropdown/Use button at all -
        that's the point of nicknames existing."""
        for nickname, full in self.device_nicknames.items():
            if nickname.lower() == target.lower():
                return full
        return target

    def _on_resolve_send_to(self):
        target = self.send_to_var.get().strip()
        if not target:
            self.resolve_status_var.set("Nothing typed yet - enter an IP address or a .local name first.")
            return

        nickname_hit = self._apply_nickname(target)
        if nickname_hit != target:
            self._log(f"'{target}' matched a saved nickname -> using '{nickname_hit}'.")
            target = nickname_hit

        if looks_like_ip_address(target):
            self.resolve_status_var.set(f"\u2713 '{target}' is already a valid IP address - ready to use.")
            return

        self.resolve_status_var.set(f"Looking up '{target}' on the network...")
        self.resolve_btn.config(state="disabled")

        async def do_resolve():
            return await asyncio.get_event_loop().run_in_executor(
                None, resolve_mdns_hostname, target, 4.0)

        def on_done(ip):
            self.resolve_btn.config(state="normal")
            if ip:
                self.resolve_status_var.set(f"\u2713 Resolved '{target}' to {ip}.")
            else:
                self.resolve_status_var.set(
                    f"\u2717 Couldn't find '{target}' on the network. Make sure the other "
                    f"computer is turned on, connected to the same Wi-Fi/network, and that "
                    f"you typed its mDNS name correctly (it usually ends in .local). If it "
                    f"worked before but stopped after reconnecting to Wi-Fi, common causes "
                    f"are: the network blocks device-to-device traffic ('client isolation' - "
                    f"common on school/guest Wi-Fi), Windows treating the network as 'Public' "
                    f"instead of 'Private' (blocks discovery by default), or the other "
                    f"computer's Bonjour/mDNS service needing a moment to restart after its "
                    f"own reconnect. As a fallback, you can always type that computer's plain "
                    f"IP address here instead.")

        def on_error(exc):
            self.resolve_btn.config(state="normal")
            self.resolve_status_var.set(f"\u2717 Lookup failed: {exc}")

        self._run_bg(do_resolve(), on_success=on_done, on_error=on_error)

    def _on_configure_keymap(self):
        dlg = KeyMappingDialog(
            self.root, self.key_mapping,
            title="EMG gesture -> keystroke mapping",
            hint_text="Type the gesture label exactly as your model outputs it,\n"
                      "then click Capture and press the key you want it to trigger.")
        self.root.wait_window(dlg)
        if dlg.result is None:
            return
        self.key_mapping = dlg.result
        if self.key_mapping:
            summary = ", ".join(f"{lbl}->{ks}" for lbl, ks in self.key_mapping.items())
            self.keymap_summary_var.set(summary)
        else:
            self.keymap_summary_var.set("No EMG gesture keys mapped yet.")
        self._log(f"EMG gesture keystroke mapping updated: {self.keymap_summary_var.get()}")
        # If classify is already running, apply the new mapping live instead
        # of requiring a restart - this only touches the gesture keystroke
        # channel, never the (separate) accel keystroke channel.
        if self.keystroke_sender is not None:
            self.keystroke_sender.set_mapping(self._resolve_key_mapping(self.key_mapping))
        self._save_settings()

    def _on_configure_accel_keymap(self):
        dlg = KeyMappingDialog(
            self.root, self.accel_key_mapping,
            title="Accelerometer -> keystroke mapping",
            hint_text="Map the accelerometer's axis states to keys. These fire from\n"
                      "the calibrated axis in the Calibrate Accel tab, independently of the EMG gesture\n"
                      "model - both can be held down at the same time. Labels are\n"
                      "'accelA' and 'accelB' (the two directions you calibrated).",
            default_labels=["accelA", "accelB"])
        self.root.wait_window(dlg)
        if dlg.result is None:
            return
        self.accel_key_mapping = dlg.result
        if self.accel_key_mapping:
            summary = ", ".join(f"{lbl}->{ks}" for lbl, ks in self.accel_key_mapping.items())
            self.accel_keymap_summary_var.set(summary)
        else:
            self.accel_keymap_summary_var.set("No accelerometer keys mapped yet.")
        self._log(f"Accelerometer keystroke mapping updated: {self.accel_keymap_summary_var.get()}")
        # Separate channel/object from the gesture keystroke sender - only
        # this one is touched.
        if self.accel_keystroke_sender is not None:
            self.accel_keystroke_sender.set_mapping(self._resolve_key_mapping(self.accel_key_mapping))
        self._save_settings()

    def _on_start_classify(self):
        if not self.connected:
            messagebox.showinfo("Not connected", "Connect devices in the Connect tab first.")
            return
        model_path = self.model_path_var.get().strip()
        if not model_path:
            messagebox.showinfo("Model required", "Choose a .eim model file first.")
            return
        use_accel = self.use_accel_var.get()
        if use_accel and self.accel_calibration is None:
            messagebox.showinfo("Calibration required",
                                 "Check 'Use accelerometer' only after calibrating in the Calibrate Accel tab, "
                                 "or run calibration first.")
            return
        if self.use_keystroke_var.get() and not self.key_mapping and not self.accel_key_mapping:
            messagebox.showinfo("No key mapping",
                                 "Click 'Configure EMG gesture -> key mapping...' and/or "
                                 "'Configure accelerometer -> key mapping...' and assign at "
                                 "least one key first, or uncheck the local keystroke option.")
            return

        send_to = self.send_to_var.get().strip() or None
        if send_to:
            nickname_hit = self._apply_nickname(send_to)
            if nickname_hit != send_to:
                self._log(f"'{send_to}' matched a saved nickname -> using '{nickname_hit}'.")
                send_to = nickname_hit
        send_port = self.send_port_var.get()
        stride_ms = self.stride_var.get()
        threshold = self.threshold_var.get()
        if not 0.0 <= threshold <= 1.0:
            messagebox.showerror("Invalid threshold", "Threshold must be between 0 and 1.")
            return

        # All output channels are constructed here whenever they COULD be
        # used (IP given / mapping present), independent of whether their
        # checkbox happens to be ticked right now. The checkboxes are read
        # live, every window, inside _gui_classify_loop() - so any one of
        # them can be flicked on or off mid-run without recreating,
        # restarting, or otherwise disturbing the others.
        #
        # self.sender itself is built a few lines down, inside start(),
        # because a .local hostname needs an mDNS lookup first (up to a
        # few seconds) and that must not block the Tk main thread here.
        self.sender = None

        self.keystroke_sender = None
        if self.key_mapping:
            try:
                self.keystroke_sender = KeystrokeSender(self._resolve_key_mapping(self.key_mapping))
                self._log(f"Local EMG gesture keystroke output ready "
                          f"(enabled={self.use_keystroke_var.get()}).")
            except Exception as e:
                self._log(f"Local EMG gesture keystroke output unavailable: {e}")
                if self.use_keystroke_var.get():
                    messagebox.showerror("Keystroke output unavailable", str(e))
                    self.sender = None
                    return

        # Independent from keystroke_sender above: separate held-key slot
        # so an accel key-press is never clobbered by the next gesture
        # classification (or vice versa) - they can be held simultaneously.
        self.accel_keystroke_sender = None
        if use_accel and self.accel_key_mapping:
            try:
                self.accel_keystroke_sender = KeystrokeSender(self._resolve_key_mapping(self.accel_key_mapping))
                self._log(f"Local accelerometer keystroke output ready "
                          f"(enabled={self.use_keystroke_var.get()}).")
            except Exception as e:
                self._log(f"Local accelerometer keystroke output unavailable: {e}")
                if self.use_keystroke_var.get():
                    messagebox.showerror("Keystroke output unavailable", str(e))
                    self.sender = None
                    self.keystroke_sender = None
                    return

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.gesture_var.set("-")
        self.accel_var.set("-")

        async def start():
            # Resolve "Send to IP or .local name" before anything else -
            # if it's a plain IP this is instant; if it's an mDNS name it
            # can take up to a few seconds, which is exactly why this
            # runs here (off the Tk main thread via run_in_executor)
            # rather than back in the synchronous part of
            # _on_start_classify above.
            if send_to:
                if looks_like_ip_address(send_to):
                    resolved_send_to = send_to
                else:
                    self._log(f"Looking up '{send_to}' via mDNS...")
                    ip = await asyncio.get_event_loop().run_in_executor(
                        None, resolve_mdns_hostname, send_to, 4.0)
                    if ip:
                        self._log(f"Resolved '{send_to}' to {ip}.")
                        resolved_send_to = ip
                    else:
                        self._log(f"Couldn't resolve '{send_to}' via mDNS - sending to it "
                                  f"exactly as typed, which will only work if this computer "
                                  f"can look it up another way.")
                        resolved_send_to = send_to
                self.sender = GestureSender(resolved_send_to, send_port)
                self._log(f"Network target ready: {resolved_send_to}:{send_port} "
                          f"(enabled={self.use_network_var.get()}).")

            runner = ImpulseRunner(model_path)
            model_info = await asyncio.get_event_loop().run_in_executor(None, runner.init)
            self.runner = runner

            # Fix for "garbage classifications for the first few seconds":
            # recorders have been streaming continuously since the Connect tab's
            # Connect step, so by the time Start is pressed they may be
            # holding a backlog of old/idle samples. The classify loop
            # below reads sequentially from index 0 of that buffer, so
            # without this reset it burns through the stale backlog first
            # (fast, since it's already buffered) and only locks onto your
            # live stream once it catches up - which is exactly the
            # "garbage, then correct after a few seconds" symptom. The
            # Record tab already does this same reset before each trial
            # (see _gui_record_loop) for the same reason.
            for r in self.recorders:
                r.rows = []
            if self.accel_recorder is not None:
                self.accel_recorder.accel_rows = []
            self._log("Cleared buffered samples so classification starts from live data.")

            stop_event = asyncio.Event()
            self.classify_stop_event = stop_event
            accel_recorder = self.accel_recorder if use_accel else None
            accel_calibration = self.accel_calibration if use_accel else None
            await self._gui_classify_loop(
                self.recorders, runner, model_info, stride_ms, threshold, self.sender,
                accel_recorder, accel_calibration, stop_event,
            )

        self.classify_running = True
        self._run_bg(start(), on_success=self._on_classify_stopped, on_error=self._on_classify_error)

    async def _gui_classify_loop(self, recorders, runner, model_info, stride_ms, threshold, sender,
                                  accel_recorder, accel_calibration, stop_event):
        recorders_sorted = sorted(recorders, key=channel_position_sort_key)
        _warn_unknown_positions(recorders_sorted)
        num_channels = sum(r.channels for r in recorders_sorted)

        params = model_info["model_parameters"]
        input_features_count = params["input_features_count"]
        labels = params["labels"]
        window_samples = input_features_count // num_channels
        if window_samples * num_channels != input_features_count:
            self._log(f"(warning) model expects {input_features_count} raw values, doesn't divide "
                       f"evenly by {num_channels} channels.")
        window_ms = window_samples / SAMPLING_RATE * 1000
        stride_samples = int(round(stride_ms / 1000 * SAMPLING_RATE))

        self._log(f"Model expects {num_channels} channels, {window_samples} samples/window "
                   f"(~{window_ms:.0f}ms @ {SAMPLING_RATE}Hz), labels={labels}. "
                   f"Classifying every {stride_ms}ms. Confidence threshold={threshold:.2f}.")

        next_window_start = 0
        window_num = 0
        last_accel_state = None
        while not stop_event.is_set():
            if accel_recorder is not None and accel_calibration is not None and accel_recorder.accel_rows:
                ax, ay, az = accel_recorder.accel_rows[-1][2:5]
                accel_state = classify_accel_state((ax, ay, az), accel_calibration)
                if accel_state != last_accel_state:
                    self._post({"type": "accel_state", "state": accel_state})
                    last_accel_state = accel_state
                if sender is not None and self.use_network_var.get():
                    try:
                        sender.update_accel(_accel_send_label(accel_state))
                    except Exception as e:
                        self._log(f"(network accel send error) {e}")

                # Independent of the EMG gesture keystroke channel below -
                # own held-key slot, so an accelA/accelB key stays held
                # (or released) correctly regardless of what the gesture
                # classifier is doing this window, and vice versa. Runs
                # every tick (not just on state change) so toggling the
                # keystroke checkbox live takes effect immediately.
                if self.accel_keystroke_sender is not None:
                    accel_key_label = accel_state if accel_state in ("accelA", "accelB") else None
                    try:
                        self.accel_keystroke_sender.update(
                            accel_key_label if self.use_keystroke_var.get() else None)
                    except Exception as e:
                        self._log(f"(accelerometer keystroke error) {e}")

            avail = min(len(r.rows) for r in recorders_sorted)
            window_end = next_window_start + window_samples
            if avail < window_end:
                await asyncio.sleep(0.01)
                continue

            window_num += 1
            features = []
            for i in range(next_window_start, window_end):
                for r in recorders_sorted:
                    features.extend(r.rows[i][2:])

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
                    self._log(f"window #{window_num} [{latency_ms:.1f}ms] -> {best_label} "
                               f"({best_score:.2f})   ({others})")
                    self._post({"type": "gesture_state", "state": best_label})
                else:
                    self._log(f"window #{window_num} [{latency_ms:.1f}ms] -> uncertain, "
                               f"best={best_label} ({best_score:.2f} < {threshold:.2f})   ({others})")
                    self._post({"type": "gesture_state", "state": "uncertain"})
            elif "anomaly" in result:
                self._log(f"window #{window_num} [{latency_ms:.1f}ms] -> anomaly score {result['anomaly']:.3f}")
            else:
                self._log(f"window #{window_num} [{latency_ms:.1f}ms] -> {result}")

            # Each output channel is gated by its own live checkbox and
            # wrapped independently - flipping one, or an error inside one,
            # can never stall or disrupt the other. Passing None keeps a
            # disabled channel cleanly "released" (no gesture held) instead
            # of silently freezing it mid-key/mid-signal.
            if sender is not None:
                try:
                    sender.update(confirmed_label if self.use_network_var.get() else None)
                except Exception as e:
                    self._log(f"(network send error) {e}")

            if self.keystroke_sender is not None:
                try:
                    self.keystroke_sender.update(confirmed_label if self.use_keystroke_var.get() else None)
                except Exception as e:
                    self._log(f"(keystroke error) {e}")

            next_window_start += stride_samples

    def _on_stop_classify(self):
        if self.classify_stop_event is not None:
            self.worker.call_soon(self.classify_stop_event.set)
        self.stop_btn.config(state="disabled")

    def _on_classify_stopped(self, _result):
        self.classify_running = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        if self.sender is not None:
            self.sender.release_all()
        if self.keystroke_sender is not None:
            self.keystroke_sender.release_all()
        if self.accel_keystroke_sender is not None:
            self.accel_keystroke_sender.release_all()
        if self.runner is not None:
            try:
                self.runner.stop()
            except Exception:
                pass
        self.status_var.set("Classification stopped.")
        self._log("Classification stopped.")

    def _on_classify_error(self, exc):
        self._on_classify_stopped(None)
        self._default_error(exc)

    # ---------------------------------------------------------------
    def _on_close(self):
        self._save_settings()
        if self.classify_stop_event is not None:
            self.worker.call_soon(self.classify_stop_event.set)
        if self.record_stop_event is not None:
            self.worker.call_soon(self.record_stop_event.set)
        if self.sender is not None:
            self.sender.release_all()
        if self.keystroke_sender is not None:
            self.keystroke_sender.release_all()
        if self.accel_keystroke_sender is not None:
            self.accel_keystroke_sender.release_all()
        if self.recorders:
            # Fire-and-forget - best effort, we don't block window close on
            # BLE teardown finishing.
            recorders = self.recorders
            self.worker.run_coro(asyncio.gather(*(r.stop_and_disconnect() for r in recorders),
                                                 return_exceptions=True))
        self.root.after(200, self.root.destroy)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(1)
