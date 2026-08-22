"""
gesture_key_mapper_gui.py
--------------------------
Standalone GUI replacement for key_receiver.py. It does everything the
original script did (listen on UDP for gesture start/stop events, turn
them into real keystrokes via pynput, safety-release stuck held keys)
PLUS a window where you build the gesture -> key mapping by physically
pressing the key you want, instead of typing its name at a terminal
prompt.

Wire format (must match classify_local.py's GestureSender): one JSON
object per UDP packet, {"label": "<gesture>", "event": "start"|"stop"}.

Usage:
    python gesture_key_mapper_gui.py
    python gesture_key_mapper_gui.py --port 5115
    python gesture_key_mapper_gui.py --config my_mapping.json
    python gesture_key_mapper_gui.py --config my_mapping.json --no-inject   # edit mapping only, don't press keys

Config file format is the same as the old key_receiver.py --config:
    {"fist": {"key": "w", "mode": "hold"},
     "pinch": {"key": "space", "mode": "tap"},
     "rest": null}

Requires: pynput  (pip install pynput)
"""

import argparse
import json
import queue
import socket
import threading
import time
import tkinter as tk
from tkinter import messagebox, filedialog

from pynput.keyboard import Controller as KeyboardController, Key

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
    _k = getattr(Key, f"f{_n}", None)
    if _k is not None:
        _SPECIAL_KEY_ALIASES[f"f{_n}"] = _k


def resolve_key(key_str):
    """'space' / 'left_ctrl' / 'f5' -> a pynput Key; a single character
    like 'w' -> that character string, which pynput also accepts
    directly. Returns None if it can't be resolved."""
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
    return getattr(resolved, "name", None) or str(resolved)

# Tkinter keysym -> the key-name string key_receiver.py's resolve_key()
# understands. Anything not in here either falls through as a literal
# single character (e.g. "w", "1", "-") or is reported as unsupported.
TK_KEYSYM_TO_KEYSTR = {
    "Return": "enter", "KP_Enter": "enter",
    "Escape": "esc",
    "Tab": "tab",
    "BackSpace": "backspace",
    "Delete": "delete",
    "Up": "up", "Down": "down", "Left": "left", "Right": "right",
    "Shift_L": "left_shift", "Shift_R": "right_shift",
    "Control_L": "left_ctrl", "Control_R": "right_ctrl",
    "Alt_L": "left_alt", "Alt_R": "right_alt",
    "Caps_Lock": "caps_lock",
    "Home": "home", "End": "end",
    "Prior": "page_up", "Next": "page_down",
    "Insert": "insert",
    "space": "space", "Space": "space",
}
for _n in range(1, 21):
    TK_KEYSYM_TO_KEYSTR[f"F{_n}"] = f"f{_n}"

# Shifted-punctuation keysyms -> the literal character, so e.g. pressing
# "!" resolves the same as if you'd typed "!" in the old text prompt.
TK_KEYSYM_TO_CHAR = {
    "exclam": "!", "at": "@", "numbersign": "#", "dollar": "$",
    "percent": "%", "asciicircum": "^", "ampersand": "&", "asterisk": "*",
    "parenleft": "(", "parenright": ")", "underscore": "_", "plus": "+",
    "braceleft": "{", "braceright": "}", "bar": "|", "colon": ":",
    "quotedbl": '"', "less": "<", "greater": ">", "question": "?",
    "asciitilde": "~", "minus": "-", "equal": "=", "bracketleft": "[",
    "bracketright": "]", "semicolon": ";", "apostrophe": "'",
    "comma": ",", "period": ".", "slash": "/", "backslash": "\\",
    "grave": "`",
}

IGNORED_KEYSYMS = {
    # Modifier taps alone don't make sense as a captured binding target
    # to bind *to* (you can still bind space/enter/etc, just not a bare
    # unaccompanied modifier acting as its own "gesture key" is fine -
    # only truly meaningless events get filtered here).
}


def keysym_to_keystr(keysym):
    """Mirrors key_receiver.resolve_key's vocabulary: returns a string
    like 'w', 'space', 'left_ctrl', 'f5' - or None if unsupported."""
    if keysym in TK_KEYSYM_TO_KEYSTR:
        return TK_KEYSYM_TO_KEYSTR[keysym]
    if keysym in TK_KEYSYM_TO_CHAR:
        return TK_KEYSYM_TO_CHAR[keysym]
    if len(keysym) == 1:
        return keysym
    return None


class KeyCaptureDialog(tk.Toplevel):
    """Modal dialog: 'press any key' -> resolves it -> pick tap/hold."""

    def __init__(self, parent, label, existing=None):
        super().__init__(parent)
        self.title(f"Set key for '{label}'")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.result = None  # will become {"key_str", "key", "mode"} or "SKIP" or None

        self.label = label
        self.captured_keystr = None
        self.captured_resolved = None

        pad = {"padx": 16, "pady": 8}
        tk.Label(self, text=f"Gesture: '{label}'", font=("", 11, "bold")).pack(**pad)
        self.status = tk.Label(self, text="Press any key now\u2026", font=("", 13), fg="#0a5")
        self.status.pack(**pad)
        tk.Label(self, text="(Esc cancels this dialog without changing the mapping)",
                 fg="#777", font=("", 9)).pack()

        mode_frame = tk.Frame(self)
        mode_frame.pack(**pad)
        self.mode_var = tk.StringVar(value=(existing or {}).get("mode", "tap"))
        tk.Radiobutton(mode_frame, text="Tap (press+release once on gesture start)",
                        variable=self.mode_var, value="tap").pack(anchor="w")
        tk.Radiobutton(mode_frame, text="Hold (press on start, release on stop)",
                        variable=self.mode_var, value="hold").pack(anchor="w")

        btn_frame = tk.Frame(self)
        btn_frame.pack(**pad)
        self.confirm_btn = tk.Button(btn_frame, text="Confirm", state="disabled",
                                      command=self._confirm)
        self.confirm_btn.pack(side="left", padx=4)
        tk.Button(btn_frame, text="Map to nothing (skip)",
                  command=self._skip).pack(side="left", padx=4)
        tk.Button(btn_frame, text="Cancel", command=self._cancel).pack(side="left", padx=4)

        self.bind("<KeyPress>", self._on_keypress)
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.focus_set()

    def _on_keypress(self, event):
        keysym = event.keysym
        if keysym == "Escape" and self.captured_keystr is None:
            self._cancel()
            return
        keystr = keysym_to_keystr(keysym)
        if keystr is None:
            self.status.config(
                text=f"'{keysym}' isn't a recognized key - try a letter, digit, "
                     f"space, enter, arrow key, ctrl/alt/shift, or f1-f20.",
                fg="#c33")
            return
        resolved = resolve_key(keystr)
        if resolved is None:
            self.status.config(text=f"Couldn't resolve '{keystr}' - try another key.", fg="#c33")
            return
        self.captured_keystr = keystr
        self.captured_resolved = resolved
        self.status.config(text=f"Captured: {describe_key(resolved)}  (press another key to change)",
                            fg="#0a5")
        self.confirm_btn.config(state="normal")

    def _confirm(self):
        self.result = {
            "key_str": self.captured_keystr,
            "key": self.captured_resolved,
            "mode": self.mode_var.get(),
        }
        self.destroy()

    def _skip(self):
        self.result = "SKIP"
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class MapperApp:
    def __init__(self, root, port, config_path, save_config_path, release_after_ms, inject):
        self.root = root
        self.port = port
        self.save_config_path = save_config_path or config_path
        self.release_after_s = release_after_ms / 1000.0
        self.inject = inject

        self.mapping = {}          # label -> {"key_str","key","mode"} or None
        self.rows = {}             # label -> (row_frame, key_label_widget, mode_label_widget)
        self.event_queue = queue.Queue()
        self.kb = KeyboardController() if inject else None
        self.held_key = None
        self.held_label = None
        self.held_since = None
        self.lock = threading.Lock()

        self._build_ui()

        if config_path:
            self._load_config(config_path, quiet=True)

        self.sock = None
        self.listener_thread = None
        if self.inject or True:  # we always listen so unmapped labels can appear live
            self._start_listener()

        self.root.after(100, self._poll_queue)
        self.root.after(200, self._check_safety_timeout)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- UI ----------

    def _build_ui(self):
        self.root.title("Gesture Key Mapper")
        self.root.geometry("640x460")

        top = tk.Frame(self.root)
        top.pack(fill="x", padx=10, pady=8)
        mode_txt = "listening + injecting keys" if self.inject else "listening only (no injection)"
        self.status_lbl = tk.Label(top, text=f"UDP port {self.port} - {mode_txt}", fg="#555")
        self.status_lbl.pack(side="left")

        btns = tk.Frame(self.root)
        btns.pack(fill="x", padx=10)
        tk.Button(btns, text="Add Label", command=self._add_label_dialog).pack(side="left", padx=2)
        tk.Button(btns, text="Load Config", command=self._load_config_dialog).pack(side="left", padx=2)
        tk.Button(btns, text="Save Config", command=self._save_config_dialog).pack(side="left", padx=2)

        header = tk.Frame(self.root)
        header.pack(fill="x", padx=10, pady=(10, 0))
        tk.Label(header, text="Label", width=18, anchor="w", font=("", 10, "bold")).pack(side="left")
        tk.Label(header, text="Key", width=14, anchor="w", font=("", 10, "bold")).pack(side="left")
        tk.Label(header, text="Mode", width=8, anchor="w", font=("", 10, "bold")).pack(side="left")

        self.table = tk.Frame(self.root)
        self.table.pack(fill="x", padx=10, pady=4)

        tk.Label(self.root, text="Log", fg="#555").pack(anchor="w", padx=10, pady=(10, 0))
        self.log = tk.Listbox(self.root, height=10)
        self.log.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def _log(self, msg):
        self.log.insert("end", msg)
        self.log.see("end")

    def _ensure_row(self, label):
        if label in self.rows:
            return
        row = tk.Frame(self.table)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, width=18, anchor="w").pack(side="left")
        key_lbl = tk.Label(row, text="(unmapped)", width=14, anchor="w", fg="#999")
        key_lbl.pack(side="left")
        mode_lbl = tk.Label(row, text="-", width=8, anchor="w")
        mode_lbl.pack(side="left")
        tk.Button(row, text="Set Key", command=lambda l=label: self._set_key(l)).pack(side="left", padx=4)
        self.rows[label] = (row, key_lbl, mode_lbl)
        if label not in self.mapping:
            self.mapping[label] = None

    def _refresh_row(self, label):
        _, key_lbl, mode_lbl = self.rows[label]
        binding = self.mapping.get(label)
        if binding is None:
            key_lbl.config(text="(unmapped/skip)", fg="#999")
            mode_lbl.config(text="-")
        else:
            key_lbl.config(text=describe_key(binding["key"]), fg="#000")
            mode_lbl.config(text=binding["mode"])

    def _add_label_dialog(self):
        top = tk.Toplevel(self.root)
        top.title("Add Label")
        tk.Label(top, text="Gesture label name:").pack(padx=10, pady=6)
        entry = tk.Entry(top)
        entry.pack(padx=10, pady=4)
        entry.focus_set()

        def submit():
            name = entry.get().strip()
            if name:
                self._ensure_row(name)
                self._refresh_row(name)
            top.destroy()

        tk.Button(top, text="Add", command=submit).pack(pady=8)
        entry.bind("<Return>", lambda e: submit())

    def _set_key(self, label):
        dlg = KeyCaptureDialog(self.root, label, existing=self.mapping.get(label))
        self.root.wait_window(dlg)
        if dlg.result == "SKIP":
            self.mapping[label] = None
            self._refresh_row(label)
            self._log(f"  '{label}' mapped to: (nothing - ignored)")
        elif dlg.result:
            self.mapping[label] = dlg.result
            self._refresh_row(label)
            self._log(f"  Mapped '{label}' -> {dlg.result['mode']} {describe_key(dlg.result['key'])}")
        # None (cancel) -> leave mapping unchanged

    # ---------- config load/save ----------

    def _load_config(self, path, quiet=False):
        try:
            with open(path) as f:
                raw = json.load(f)
        except (OSError, ValueError) as e:
            messagebox.showerror("Load failed", f"Couldn't read {path}:\n{e}")
            return
        for label, binding in raw.items():
            self._ensure_row(label)
            if binding is None:
                self.mapping[label] = None
            else:
                resolved = resolve_key(binding["key"])
                if resolved is None:
                    self._log(f"  (warning) couldn't resolve key '{binding['key']}' for '{label}' - skipping.")
                    continue
                self.mapping[label] = {"key_str": binding["key"], "key": resolved,
                                        "mode": binding.get("mode", "tap")}
            self._refresh_row(label)
        if not quiet:
            self._log(f"Loaded mapping from {path}")

    def _load_config_dialog(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if path:
            self._load_config(path)

    def _save_config_dialog(self):
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                             filetypes=[("JSON", "*.json")],
                                             initialfile=self.save_config_path or "gesture_mapping.json")
        if path:
            self._save_config(path)

    def _save_config(self, path):
        out = {
            label: (None if binding is None else {"key": binding["key_str"], "mode": binding["mode"]})
            for label, binding in self.mapping.items()
        }
        try:
            with open(path, "w") as f:
                json.dump(out, f, indent=2)
            self.save_config_path = path
            self._log(f"Saved mapping to {path}")
        except OSError as e:
            messagebox.showerror("Save failed", f"Couldn't save to {path}:\n{e}")

    # ---------- UDP listener (background thread) ----------

    def _start_listener(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", self.port))
        self.sock.settimeout(0.5)
        self.listener_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.listener_thread.start()

    def _listen_loop(self):
        while True:
            try:
                data, addr = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                return  # socket closed on shutdown
            try:
                msg = json.loads(data.decode("utf-8"))
                label, event = msg["label"], msg["event"]
            except (ValueError, KeyError):
                self.event_queue.put(("bad_packet", str(data[:100])))
                continue
            self.event_queue.put(("gesture", label, event))

    def _poll_queue(self):
        try:
            while True:
                item = self.event_queue.get_nowait()
                if item[0] == "bad_packet":
                    self._log(f"  (warning) malformed packet: {item[1]}")
                else:
                    _, label, event = item
                    self._ensure_row(label)
                    self._refresh_row(label)
                    self._handle_gesture(label, event)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    # ---------- injection (same behavior as key_receiver.KeyReceiver) ----------

    def _handle_gesture(self, label, event):
        binding = self.mapping.get(label)
        self._log(f"  <- {label} {event}" + ("" if binding else "  (unmapped)"))
        if not self.inject or binding is None:
            return
        resolved, mode = binding["key"], binding["mode"]
        with self.lock:
            if event == "start":
                if mode == "tap":
                    self.kb.press(resolved)
                    time.sleep(0.05)
                    self.kb.release(resolved)
                    self._log(f"  [tap] {label} -> {describe_key(resolved)}")
                else:
                    if self.held_label != label:
                        self._release_held()
                        self.kb.press(resolved)
                        self.held_key, self.held_label = resolved, label
                        self.held_since = time.time()
                        self._log(f"  [hold] {label} -> {describe_key(resolved)} DOWN")
            elif event == "stop":
                if mode == "hold" and self.held_label == label:
                    self._release_held()

    def _release_held(self):
        if self.held_key is not None:
            self.kb.release(self.held_key)
            self._log(f"  [release] {self.held_label} -> {describe_key(self.held_key)} UP")
        self.held_key = None
        self.held_label = None
        self.held_since = None

    def _check_safety_timeout(self):
        if self.inject:
            with self.lock:
                if self.held_since is not None and (time.time() - self.held_since) > self.release_after_s:
                    self._log(f"  (safety) no 'stop' for '{self.held_label}' within "
                              f"{self.release_after_s:.1f}s - force-releasing.")
                    self._release_held()
        self.root.after(200, self._check_safety_timeout)

    def _on_close(self):
        with self.lock:
            self._release_held()
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="GUI mapping editor / receiver for gesture -> key bindings.")
    ap.add_argument("--port", type=int, default=5115)
    ap.add_argument("--config", type=str, default=None,
                     help="Existing mapping JSON to load on start.")
    ap.add_argument("--save-config", dest="save_config", type=str, default=None,
                     help="Default path suggested when you click Save Config.")
    ap.add_argument("--release-after-ms", dest="release_after_ms", type=int, default=3000)
    ap.add_argument("--no-inject", dest="inject", action="store_false",
                     help="Just watch/build the mapping - don't actually press any keys.")
    args = ap.parse_args()

    root = tk.Tk()
    MapperApp(root, args.port, args.config, args.save_config, args.release_after_ms, args.inject)
    root.mainloop()


if __name__ == "__main__":
    main()
