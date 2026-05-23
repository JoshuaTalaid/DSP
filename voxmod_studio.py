import threading
import tkinter as tk
from tkinter import ttk
import serial
import customtkinter as ctk
import numpy as np
import pyaudio
from PIL import Image, ImageDraw, ImageFont, ImageTk
from pedalboard import (
    Pedalboard,
    Reverb,
    Delay,
    Compressor,
    Limiter,
    Gain,
    LowShelfFilter,
    HighShelfFilter,
    HighpassFilter,
    PeakFilter,
)


class ScopeMaximizeWindow(ctk.CTkToplevel):
    """Large floating view of spectrogram + waveform; follows main app zoom and live buffers."""

    def __init__(self, master: "VoxModMaster"):
        super().__init__(master)
        self.master_app = master
        self.title("Spectrogram & waveform (maximized)")
        self.geometry("1100x820")
        self.minsize(800, 600)

        self._spec_canvas_ref = None
        self._wave_canvas_ref = None

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=12)
        ctk.CTkLabel(
            top,
            text="Follows main window zoom · Live buffers while processing",
            font=("Arial", 11),
            text_color="gray",
        ).pack(side="left")

        self.img_w = 960
        self.img_h_spec = 380
        self.img_h_wave = 196

        spec_row = ctk.CTkFrame(self, fg_color="transparent")
        spec_row.pack(pady=8, padx=16, fill="x")
        ctk.CTkLabel(spec_row, text="SPECTROGRAM", font=("Arial", 13, "bold")).pack(
            anchor="w"
        )
        self._spec_host = ctk.CTkFrame(self, fg_color="transparent")
        self._spec_host.pack(padx=16)
        self.spec_canvas = tk.Canvas(
            self._spec_host,
            width=self.img_w,
            height=self.img_h_spec,
            highlightthickness=0,
            bg="#0f1419",
        )
        self.spec_scroll = ttk.Scrollbar(
            self._spec_host,
            orient=tk.HORIZONTAL,
            command=self.spec_canvas.xview,
        )
        self.spec_canvas.configure(xscrollcommand=self.spec_scroll.set)
        self.spec_canvas.pack(side=tk.TOP)
        self.spec_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        ctk.CTkLabel(self, text="WAVEFORM", font=("Arial", 13, "bold")).pack(
            anchor="w", padx=16, pady=(12, 4)
        )
        self._wave_host = ctk.CTkFrame(self, fg_color="transparent")
        self._wave_host.pack(padx=16, pady=(0, 16))
        self.wave_canvas = tk.Canvas(
            self._wave_host,
            width=self.img_w,
            height=self.img_h_wave,
            highlightthickness=0,
            bg="#ffffff",
        )
        self.wave_scroll = ttk.Scrollbar(
            self._wave_host,
            orient=tk.HORIZONTAL,
            command=self.wave_canvas.xview,
        )
        self.wave_canvas.configure(xscrollcommand=self.wave_scroll.set)
        self.wave_canvas.pack(side=tk.TOP)
        self.wave_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        master._register_max_scope_window(self)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    def _on_close(self):
        self.master_app._unregister_max_scope_window(self)
        self.destroy()

    def _tick(self):
        if not self.winfo_exists():
            return
        try:
            cw = self.master_app.scope_plot_pixel_width(self.img_w)
            pil_s, pil_w = self.master_app.render_scope_pil_pair(
                cw, self.img_h_spec, cw, self.img_h_wave
            )
            self._spec_canvas_ref = ImageTk.PhotoImage(pil_s)
            self._wave_canvas_ref = ImageTk.PhotoImage(pil_w)
            self.spec_canvas.delete("all")
            self.spec_canvas.create_image(0, 0, anchor=tk.NW, image=self._spec_canvas_ref)
            self.spec_canvas.configure(scrollregion=(0, 0, cw, self.img_h_spec))
            self.spec_canvas.xview_moveto(1.0)
            self.wave_canvas.delete("all")
            self.wave_canvas.create_image(0, 0, anchor=tk.NW, image=self._wave_canvas_ref)
            self.wave_canvas.configure(scrollregion=(0, 0, cw, self.img_h_wave))
            self.wave_canvas.xview_moveto(1.0)
        except Exception:
            pass
        self.after(40, self._tick)


class VoxModMaster(ctk.CTk):
    WIN_MIN_W = 880
    WIN_MIN_H = 780
    TIME_ZOOM_CHOICES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    FREQ_ZOOM_CHOICES = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)

    @staticmethod
    def _zoom_choice_labels(values: tuple[float, ...]) -> list[str]:
        return [f"×{v:g}" for v in values]

    def __init__(self):
        super().__init__()

        self.title("VoxMod Studio - Batcave Edition")
        self.geometry("1040x920")
        self.minsize(self.WIN_MIN_W, self.WIN_MIN_H)    

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.is_running = False
        self.environment = "Dry/Direct"
        self.echo_enabled = False
        self.current_volume = 0.0
        self.CHUNK = 2048
        self.RATE = 8000
        self.p = pyaudio.PyAudio()
        self._audio_thread: threading.Thread | None = None

        self.SPEC_ROWS = 144
        self.SPEC_COLS = 220
        self.SPEC_MAX_HZ = 8000.0
        self.SPEC_IMG_W = 420
        self.SPEC_IMG_H = 228
        self._spec_lock = threading.Lock()
        self._spec_fill_db = -78.0
        self._spec_roll = np.full(
            (self.SPEC_ROWS, self.SPEC_COLS), self._spec_fill_db, dtype=np.float32
        )
        self._spec_canvas_ref = None

        # More rows ⇒ finer time resolution within each buffer column (oscilloscope-style trace)
        self.WAVE_ROWS = 128
        self.WAVE_COLS = self.SPEC_COLS
        self.WAVE_IMG_W = self.SPEC_IMG_W
        self.WAVE_IMG_H = 118
        self._wave_roll = np.zeros((self.WAVE_ROWS, self.WAVE_COLS), dtype=np.float32)
        self._wave_canvas_ref = None
        self._tooltip_render_spec_w = self.SPEC_IMG_W
        self._tooltip_render_wave_w = self.WAVE_IMG_W

        self.scope_time_zoom = 1.0
        self.scope_freq_zoom = 1.0
        self._max_scope_windows: list[ScopeMaximizeWindow] = []

        self._history_snapshots: list[dict] = []
        self._session_snap_idx: int | None = None
        self._session_spec_cols: list[np.ndarray] = []
        self._session_wave_cols: list[np.ndarray] = []
        self._session_cards: dict[int, dict] = {}
        self._layout_after_id = None

        self._tooltip_spec: np.ndarray | None = None
        self._tooltip_wave: np.ndarray | None = None
        self._tooltip_hz_max: float = self.SPEC_MAX_HZ
        self._tooltip_span_s: float = 0.0
        self._tip_win: tk.Toplevel | None = None
        self._tip_label: tk.Label | None = None
        self._tip_after_id = None
        self._tip_poll_id = None
        self._tip_hover_kind: str | None = None
        self._tip_hover_widget: tk.Widget | None = None

        self.ser = serial.Serial('COM4', 460800, timeout=1)

        self.setup_ui()
        self.update_visuals()

    def _register_max_scope_window(self, w: ScopeMaximizeWindow):
        if w not in self._max_scope_windows:
            self._max_scope_windows.append(w)

    def _unregister_max_scope_window(self, w: ScopeMaximizeWindow):
        if w in self._max_scope_windows:
            self._max_scope_windows.remove(w)

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        self.header = ctk.CTkLabel(self, text="VOICE MOD", font=("Impact", 42), text_color="#3498DB")
        self.header.grid(row=0, column=0, pady=(12, 2))

        self.progress_bar = ctk.CTkProgressBar(self, height=15, progress_color="#3498DB")
        self.progress_bar.set(0)
        self.progress_bar.grid(row=1, column=0, sticky="ew", padx=36, pady=(2, 6))

        main_row = ctk.CTkFrame(self, fg_color="transparent")
        main_row.grid(row=2, column=0, sticky="nsew", padx=16, pady=(0, 10))
        main_row.grid_columnconfigure(0, weight=0, minsize=220)
        main_row.grid_columnconfigure(1, weight=1, minsize=280)
        main_row.grid_columnconfigure(2, weight=0, minsize=200)
        main_row.grid_rowconfigure(0, weight=1)

        # --- Left ---
        self.ctrl_frame = ctk.CTkFrame(main_row, corner_radius=20)
        self.ctrl_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ctk.CTkLabel(
            self.ctrl_frame, text="ENVIRONMENT SELECTOR", font=("Arial", 12, "bold")
        ).pack(pady=(20, 0))
        self.env_menu = ctk.CTkOptionMenu(
            self.ctrl_frame,
            values=["Dry/Direct", "Studio Room", "Concert Hall", "Deep Cave"],
            command=self.set_env,
        )
        self.env_menu.pack(pady=14, padx=14, fill="x")
        self.echo_check = ctk.CTkCheckBox(
            self.ctrl_frame, text="Extra Delay (Slapback)", command=self.sync_toggles
        )
        self.echo_check.pack(pady=16, padx=10)
        ctk.CTkButton(
            self.ctrl_frame,
            text="Maximize scope",
            command=self._open_max_scope,
        ).pack(pady=10, padx=14, fill="x")

        # --- Center ---
        self.vis_wrap = ctk.CTkFrame(main_row, corner_radius=12, fg_color=("gray90", "gray17"))
        self.vis_wrap.grid(row=0, column=1, sticky="nsew", padx=(0, 10))
        self.vis_wrap.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self.vis_wrap,
            text="SPECTROGRAM (processed)",
            font=("Arial", 12, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 2))
        ctk.CTkLabel(
            self.vis_wrap,
            text="Time →  ·  0 Hz bottom … 8 kHz top",
            font=("Arial", 10),
            text_color="gray",
        ).grid(row=1, column=0, sticky="w", padx=12, pady=(0, 2))

        zoom_row = ctk.CTkFrame(self.vis_wrap, fg_color="transparent")
        zoom_row.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 2))
        ctk.CTkLabel(zoom_row, text="Zoom:", font=("Arial", 10, "bold")).pack(
            side="left", padx=(0, 6)
        )
        ctk.CTkLabel(zoom_row, text="Time", font=("Arial", 10)).pack(side="left", padx=(0, 4))
        t_labels = self._zoom_choice_labels(self.TIME_ZOOM_CHOICES)
        self.time_zoom_menu = ctk.CTkOptionMenu(
            zoom_row,
            values=t_labels,
            width=72,
            command=self._on_time_zoom_pick,
        )
        self.time_zoom_menu.set("×1")
        self.time_zoom_menu.pack(side="left", padx=2)
        ctk.CTkLabel(zoom_row, text="Freq", font=("Arial", 10)).pack(side="left", padx=(10, 4))
        f_labels = self._zoom_choice_labels(self.FREQ_ZOOM_CHOICES)
        self.freq_zoom_menu = ctk.CTkOptionMenu(
            zoom_row,
            values=f_labels,
            width=72,
            command=self._on_freq_zoom_pick,
        )
        self.freq_zoom_menu.set("×1")
        self.freq_zoom_menu.pack(side="left", padx=2)
        ctk.CTkButton(zoom_row, text="Reset", width=52, command=self._reset_zoom).pack(
            side="left", padx=(12, 0)
        )

        spec_row = ctk.CTkFrame(self.vis_wrap, fg_color="transparent")
        spec_row.grid(row=3, column=0, sticky="ew", padx=6, pady=(2, 4))
        spec_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            spec_row,
            text="8 kHz\n\n\n\n4 kHz\n\n\n\n0 Hz",
            font=("Arial", 9),
            justify="right",
            width=38,
        ).grid(row=0, column=0, sticky="ns", padx=(0, 4))
        self._spec_plot_host = ctk.CTkFrame(spec_row, fg_color="transparent")
        self._spec_plot_host.grid(row=0, column=1, sticky="ew")
        self.spec_canvas = tk.Canvas(
            self._spec_plot_host,
            width=self.SPEC_IMG_W,
            height=self.SPEC_IMG_H,
            highlightthickness=0,
            bg="#0f1419",
        )
        self.spec_scroll = ttk.Scrollbar(
            self._spec_plot_host,
            orient=tk.HORIZONTAL,
            command=self.spec_canvas.xview,
        )
        self.spec_canvas.configure(xscrollcommand=self.spec_scroll.set)
        self.spec_canvas.pack(side=tk.TOP)
        self.spec_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        self.buffer_hint = ctk.CTkLabel(
            self.vis_wrap,
            text="",
            font=("Arial", 9),
            text_color="gray",
        )
        self.buffer_hint.grid(row=4, column=0, sticky="w", padx=12, pady=(0, 6))
        self._update_buffer_hint()

        ctk.CTkLabel(
            self.vis_wrap,
            text="WAVEFORM (processed, time →)",
            font=("Arial", 12, "bold"),
        ).grid(row=5, column=0, sticky="w", padx=12, pady=(2, 2))

        wave_row = ctk.CTkFrame(self.vis_wrap, fg_color="transparent")
        wave_row.grid(row=6, column=0, sticky="ew", padx=6, pady=(0, 10))
        wave_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(wave_row, text="+\n\n\n\n0\n\n\n\n−", font=("Arial", 9), width=20).grid(
            row=0, column=0, sticky="ns", padx=(0, 4)
        )
        self._wave_plot_host = ctk.CTkFrame(wave_row, fg_color="transparent")
        self._wave_plot_host.grid(row=0, column=1, sticky="ew")
        self.wave_canvas = tk.Canvas(
            self._wave_plot_host,
            width=self.WAVE_IMG_W,
            height=self.WAVE_IMG_H,
            highlightthickness=0,
            bg="#ffffff",
        )
        self.wave_scroll = ttk.Scrollbar(
            self._wave_plot_host,
            orient=tk.HORIZONTAL,
            command=self.wave_canvas.xview,
        )
        self.wave_canvas.configure(xscrollcommand=self.wave_scroll.set)
        self.wave_canvas.pack(side=tk.TOP)
        self.wave_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        # --- Right: session history ---
        self._log_wrap = ctk.CTkFrame(main_row, corner_radius=12, fg_color=("gray90", "gray17"))
        log_wrap = self._log_wrap
        log_wrap.grid(row=0, column=2, sticky="nsew")
        log_wrap.grid_rowconfigure(2, weight=1)
        ctk.CTkLabel(
            log_wrap, text="SESSION HISTORY", font=("Arial", 12, "bold")
        ).grid(row=0, column=0, sticky="w", padx=10, pady=(10, 2))
        self._history_hint = ctk.CTkLabel(
            log_wrap,
            text="One card per environment segment while live. Changing preset ends the segment and starts a new log (duration resets).",
            font=("Arial", 9),
            text_color="gray",
            wraplength=200,
            justify="left",
        )
        self._history_hint.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 6))

        self.history_scroll = ctk.CTkScrollableFrame(log_wrap, fg_color="transparent")
        self.history_scroll.grid(row=2, column=0, sticky="nsew", padx=6, pady=(0, 10))

        footer = ctk.CTkFrame(main_row, fg_color="transparent")
        footer.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        footer.grid_columnconfigure(0, weight=1)

        self.btn = ctk.CTkButton(
            footer,
            text="START LIVE VOICE",
            height=50,
            font=("Arial", 18, "bold"),
            fg_color="#3498DB",
            hover_color="#2980B9",
            command=self.toggle_system,
        )
        self.btn.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        self.status_label = ctk.CTkLabel(footer, text="Status: Ready", font=("Arial", 11))
        self.status_label.grid(row=1, column=0, pady=(0, 0))

        self.bind("<Configure>", self._schedule_layout_resize)

        self.spec_canvas.bind("<Motion>", self._on_spec_scope_motion)
        self.spec_canvas.bind("<Leave>", self._on_spec_scope_leave)
        self.wave_canvas.bind("<Motion>", self._on_wave_scope_motion)
        self.wave_canvas.bind("<Leave>", self._on_wave_scope_leave)

    def _on_spec_scope_motion(self, event):
        if not self.is_running:
            return
        self._tip_hover_kind = "spec"
        self._tip_hover_widget = event.widget
        self._schedule_scope_tooltip("spec", event)

    def _on_wave_scope_motion(self, event):
        if not self.is_running:
            return
        self._tip_hover_kind = "wave"
        self._tip_hover_widget = event.widget
        self._schedule_scope_tooltip("wave", event)

    def _on_spec_scope_leave(self, _event=None):
        self._hide_scope_tooltip()

    def _on_wave_scope_leave(self, _event=None):
        self._hide_scope_tooltip()

    def _cancel_tip_poll(self):
        if self._tip_poll_id is not None:
            try:
                self.after_cancel(self._tip_poll_id)
            except Exception:
                pass
            self._tip_poll_id = None

    def _schedule_scope_tooltip(self, kind: str, event):
        if self._tip_after_id is not None:
            try:
                self.after_cancel(self._tip_after_id)
            except Exception:
                pass
        self._tip_after_id = self.after(
            40, lambda k=kind, ev=event: self._update_scope_tooltip(k, ev)
        )

    def _schedule_tip_poll(self):
        self._cancel_tip_poll()
        self._tip_poll_id = self.after(75, self._tip_poll_refresh)

    def _tip_poll_refresh(self):
        self._tip_poll_id = None
        kind = self._tip_hover_kind
        wdg = self._tip_hover_widget
        if not kind or wdg is None:
            return
        try:
            if not wdg.winfo_exists():
                return
        except Exception:
            return
        if not self.is_running:
            self._hide_scope_tooltip()
            return
        px, py = self.winfo_pointerx(), self.winfo_pointery()
        rx, ry = wdg.winfo_rootx(), wdg.winfo_rooty()
        rw, rh = wdg.winfo_width(), wdg.winfo_height()
        if px < rx or px >= rx + rw or py < ry or py >= ry + rh:
            return
        ev = type(
            "Ev",
            (),
            {
                "x": px - rx,
                "y": py - ry,
                "widget": wdg,
                "x_root": px,
                "y_root": py,
            },
        )()
        self._update_scope_tooltip(kind, ev)
        self._schedule_tip_poll()

    def _hide_scope_tooltip(self):
        self._cancel_tip_poll()
        self._tip_hover_kind = None
        self._tip_hover_widget = None
        if self._tip_after_id is not None:
            try:
                self.after_cancel(self._tip_after_id)
            except Exception:
                pass
            self._tip_after_id = None
        if self._tip_win is not None:
            try:
                self._tip_win.withdraw()
            except Exception:
                pass

    def _ensure_tip_window(self):
        if self._tip_win is not None:
            return
        self._tip_win = tk.Toplevel(self)
        self._tip_win.wm_overrideredirect(True)
        try:
            self._tip_win.attributes("-topmost", True)
        except Exception:
            pass
        self._tip_label = tk.Label(
            self._tip_win,
            text="",
            bg="#1e2a35",
            fg="#ecf0f1",
            font=("Segoe UI", 9),
            justify=tk.LEFT,
            padx=8,
            pady=6,
        )
        self._tip_label.pack()
        self._tip_win.withdraw()

    def _update_scope_tooltip(self, kind: str, event):
        self._tip_after_id = None
        if not self.is_running:
            self._hide_scope_tooltip()
            return
        if kind == "spec" and self._tooltip_spec is None:
            return
        if kind == "wave" and self._tooltip_wave is None:
            return

        wx = getattr(event, "x", 0)
        wy = getattr(event, "y", 0)
        wdg = event.widget
        try:
            lw = wdg.winfo_width()
            lh = wdg.winfo_height()
        except Exception:
            return
        if lw < 4 or lh < 4:
            return

        dt = self.CHUNK / float(self.RATE)
        lines = ["Instant (pixel under cursor)", "— not the session average —", ""]

        span = float(self._tooltip_span_s) if self._tooltip_span_s > 0 else self.SPEC_COLS * dt

        if kind == "spec":
            sc = self._tooltip_spec
            h, w = sc.shape
            hz_max = float(self._tooltip_hz_max)
            img_w = max(1, int(self._tooltip_render_spec_w or self.SPEC_IMG_W))
            spec_h = self.SPEC_IMG_H
            ix = int(np.clip(wdg.canvasx(wx), 0, img_w - 1))
            iy = int(np.clip(wdg.canvasy(wy), 0, spec_h - 1))
            col = int(np.clip(round(ix / max(img_w - 1, 1) * (w - 1)), 0, w - 1))
            frac_y = iy / max(spec_h - 1, 1)
            rsi = int(np.clip(round((h - 1) * (1.0 - frac_y)), 0, h - 1))
            dbv = float(sc[rsi, col])
            hz = (rsi + 0.5) / max(h, 1) * hz_max
            t_cent = (col + 0.5) / max(w, 1) * span
            lines.append(f"Frequency: {hz:.0f} Hz  (within view 0–{hz_max:.0f} Hz)")
            lines.append(f"Time in view: {t_cent*1000:.1f} ms  (span ≈ {span:.2f} s)")
            lines.append(f"Level: {dbv:.1f} dB")
        else:
            wc = self._tooltip_wave
            H, Wc = wc.shape
            img_w = max(1, int(self._tooltip_render_wave_w or self.WAVE_IMG_W))
            ix = int(np.clip(wdg.canvasx(wx), 0, img_w - 1))
            fx = ix / max(img_w - 1, 1)
            npts = max(H * Wc, 1)
            k = int(np.clip(round(fx * (npts - 1)), 0, npts - 1))
            c = k // H
            r = k % H
            amp = float(wc[r, c])
            t_cent = (k + 0.5) / max(npts, 1) * span
            lines.append(f"Time along trace: {t_cent*1000:.1f} ms  (span ≈ {span:.2f} s)")
            lines.append(f"Norm. amplitude: {amp:+.3f}  (peak-norm. per chunk)")

        text = "\n".join(lines)
        self._ensure_tip_window()
        if self._tip_label is not None:
            self._tip_label.configure(text=text)
        try:
            xr = event.x_root + 14
            yr = event.y_root + 14
            self._tip_win.geometry(f"+{xr}+{yr}")
            self._tip_win.deiconify()
        except Exception:
            pass
        self._schedule_tip_poll()

    def _schedule_layout_resize(self, event):
        if event.widget != self:
            return
        if self._layout_after_id is not None:
            self.after_cancel(self._layout_after_id)
        self._layout_after_id = self.after(100, self._apply_layout_from_window)

    def _apply_layout_from_window(self):
        self._layout_after_id = None
        try:
            w = max(self.WIN_MIN_W, self.winfo_width())
        except tk.TclError:
            return
        # Reserve: left ~232, right ~216, padding ~100 → center scope width (grows with window)
        center_budget = max(280, w - 232 - 216 - 100)
        self.SPEC_IMG_W = center_budget
        self.WAVE_IMG_W = center_budget
        try:
            self.spec_canvas.configure(width=self.SPEC_IMG_W, height=self.SPEC_IMG_H)
            self.wave_canvas.configure(width=self.WAVE_IMG_W, height=self.WAVE_IMG_H)
        except Exception:
            pass
        try:
            lw = max(160, int(self._log_wrap.winfo_width()) - 24)
            self._history_hint.configure(wraplength=lw)
        except Exception:
            pass
        self._update_buffer_hint()
        self._refresh_scope_images()

    def _update_buffer_hint(self):
        span_s = self.SPEC_COLS * self.CHUNK / float(self.RATE)
        self.buffer_hint.configure(
            text=f"≈ {span_s:.1f} s rolling buffer · ×1 = newest columns; ×<1 = full buffer, wider plot + scrollbar (finer time detail)"
        )

    def _parse_zoom_menu(self, label: str, choices: tuple[float, ...]) -> float:
        s = label.replace("×", "").strip()
        try:
            v = float(s)
        except ValueError:
            v = choices[0]
        nearest = min(choices, key=lambda x: abs(x - v))
        return float(nearest)

    def _on_time_zoom_pick(self, label: str):
        self.scope_time_zoom = self._parse_zoom_menu(label, self.TIME_ZOOM_CHOICES)
        self.time_zoom_menu.set(f"×{self.scope_time_zoom:g}")

    def _on_freq_zoom_pick(self, label: str):
        self.scope_freq_zoom = self._parse_zoom_menu(label, self.FREQ_ZOOM_CHOICES)
        self.freq_zoom_menu.set(f"×{self.scope_freq_zoom:g}")

    def _reset_zoom(self):
        self.scope_time_zoom = 1.0
        self.scope_freq_zoom = 1.0
        self.time_zoom_menu.set("×1")
        self.freq_zoom_menu.set("×1")

    def _open_max_scope(self):
        ScopeMaximizeWindow(self)

    def _snap_visual_state(self):
        with self._spec_lock:
            return self._spec_roll.copy(), self._wave_roll.copy()

    def scope_plot_pixel_width(self, viewport_w: int) -> int:
        """Raster width for live scope; ×<1 time zoom uses a wider bitmap + horizontal scroll (no column merge)."""
        tz = max(float(self.scope_time_zoom), 0.01)
        vw = max(1, int(viewport_w))
        if tz >= 1.0:
            return vw
        return max(1, min(9600, int(round(vw / tz))))

    def _time_zoom_matrix(self, matrix: np.ndarray, time_zoom: float) -> np.ndarray:
        """Time zoom: ×>1 show fewer newest columns (magnify). ×<1 keep all columns; plot width + scroll expands detail."""
        _, w = matrix.shape
        tz = max(float(time_zoom), 0.01)
        if tz >= 1.0:
            vis = max(8, min(w, int(round(w / tz))))
            return matrix[:, w - vis : w]
        return matrix[:, :]

    def _freq_crop_spec(self, spec: np.ndarray, freq_zoom: float) -> np.ndarray:
        h, _w = spec.shape
        vis = max(16, min(h, int(round(h / max(freq_zoom, 1.0)))))
        return spec[:vis, :]

    def set_env(self, choice):
        if choice == self.environment:
            if not self.is_running:
                self._reset_visual_buffers()
            return
        if self.is_running:
            self._rotate_session_to_environment(choice)
            self.environment = choice
            self._reset_visual_buffers()
        else:
            self.environment = choice
            self._reset_visual_buffers()

    def sync_toggles(self):
        self.echo_enabled = self.echo_check.get()

    def _reset_visual_buffers(self):
        with self._spec_lock:
            self._spec_roll.fill(self._spec_fill_db)
            self._wave_roll.fill(0.0)

    def _ensure_session_history_capacity(self, max_sessions: int = 48):
        """Before logging a new session, drop oldest entries if at capacity; rebuild cards only when trimming."""
        if len(self._history_snapshots) < max_sessions:
            return
        while len(self._history_snapshots) >= max_sessions:
            self._history_snapshots.pop(0)
        for w in self.history_scroll.winfo_children():
            w.destroy()
        self._session_cards.clear()
        for idx, snap in enumerate(self._history_snapshots):
            self._add_session_card(idx, snap["line"], snap.get("finalized", False))

    def _build_session_card_ui(self, idx: int, title: str, finalized: bool) -> dict:
        fr = ctk.CTkFrame(
            self.history_scroll,
            corner_radius=10,
            border_width=2,
            border_color="#3498DB",
            fg_color=("gray86", "gray22"),
        )
        fr.pack(fill="x", pady=5, padx=4)
        t = ctk.CTkLabel(fr, text=title, font=("Arial", 12, "bold"), anchor="w")
        t.pack(fill="x", padx=10, pady=(8, 2))
        hint = (
            "Click — full session (horizontal scroll)"
            if finalized
            else "Click — preview (still recording…)"
        )
        h = ctk.CTkLabel(fr, text=hint, font=("Arial", 9), text_color="gray", anchor="w")
        h.pack(fill="x", padx=10, pady=(0, 8))

        def open_s(_e=None, i=idx):
            self._open_session_snapshot(i)

        for w in (fr, t, h):
            w.bind("<Button-1>", open_s)
            try:
                w.configure(cursor="hand2")
            except Exception:
                pass
        return {"frame": fr, "title": t, "hint": h}

    def _add_session_card(self, idx: int, title: str, finalized: bool):
        self._session_cards[idx] = self._build_session_card_ui(idx, title, finalized)

    def _update_session_card(self, idx: int):
        c = self._session_cards.get(idx)
        if not c:
            return
        snap = self._history_snapshots[idx]
        env = snap.get("environment", "?")
        dur = float(snap.get("duration_sec", 0.0))
        c["title"].configure(text=f"{env} · {dur:.2f} s session")
        c["hint"].configure(text="Click — full session (horizontal scroll)")

    def _open_session_snapshot(self, idx: int):
        if 0 <= idx < len(self._history_snapshots):
            SnapshotSessionWindow(self, self._history_snapshots[idx])

    def _apply_session_columns_to_snapshot(
        self, idx: int, cols_s: list, cols_w: list
    ):
        snap = self._history_snapshots[idx]
        env = snap["environment"]
        if not cols_s:
            spec = np.full((self.SPEC_ROWS, 1), self._spec_fill_db, dtype=np.float32)
            wave = np.zeros((self.WAVE_ROWS, 1), dtype=np.float32)
        else:
            spec = np.column_stack(cols_s).astype(np.float32)
            wave = np.column_stack(cols_w).astype(np.float32)
        n = spec.shape[1]
        dur = n * self.CHUNK / float(self.RATE)
        snap["spec"] = spec
        snap["wave"] = wave
        snap["duration_sec"] = dur
        snap["line"] = f"{env} · {dur:.2f} s"
        snap["finalized"] = True

    def _finalize_active_session(self):
        idx = self._session_snap_idx
        if idx is None:
            return
        with self._spec_lock:
            cols_s = [c.copy() for c in self._session_spec_cols]
            cols_w = [c.copy() for c in self._session_wave_cols]
            self._session_spec_cols = []
            self._session_wave_cols = []
            self._session_snap_idx = None
        self._apply_session_columns_to_snapshot(idx, cols_s, cols_w)
        self._update_session_card(idx)

    def _rotate_session_to_environment(self, new_env: str):
        """End current live segment and start a new one (duration reset) without losing audio columns."""
        self._ensure_session_history_capacity()
        with self._spec_lock:
            idx_old = self._session_snap_idx
            cols_s = [c.copy() for c in self._session_spec_cols]
            cols_w = [c.copy() for c in self._session_wave_cols]
            self._session_spec_cols = []
            self._session_wave_cols = []
            snap_new = {
                "environment": new_env,
                "duration_sec": 0.0,
                "line": f"Recording · {new_env}",
                "spec": np.full((self.SPEC_ROWS, 1), self._spec_fill_db, dtype=np.float32),
                "wave": np.zeros((self.WAVE_ROWS, 1), dtype=np.float32),
                "meta": {"event": "session"},
                "finalized": False,
            }
            self._history_snapshots.append(snap_new)
            new_idx = len(self._history_snapshots) - 1
            self._session_snap_idx = new_idx
        if idx_old is not None:
            self._apply_session_columns_to_snapshot(idx_old, cols_s, cols_w)
            self._update_session_card(idx_old)
        self._add_session_card(new_idx, f"Recording · {new_env}", finalized=False)

    def _start_new_session_segment(self, env: str):
        self._ensure_session_history_capacity()
        snap = {
            "environment": env,
            "duration_sec": 0.0,
            "line": f"Recording · {env}",
            "spec": np.full((self.SPEC_ROWS, 1), self._spec_fill_db, dtype=np.float32),
            "wave": np.zeros((self.WAVE_ROWS, 1), dtype=np.float32),
            "meta": {"event": "session"},
            "finalized": False,
        }
        self._history_snapshots.append(snap)
        idx = len(self._history_snapshots) - 1
        with self._spec_lock:
            self._session_snap_idx = idx
            self._session_spec_cols = []
            self._session_wave_cols = []
        self._add_session_card(idx, f"Recording · {env}", finalized=False)

    def update_visuals(self):
        if self.is_running:
            self.progress_bar.set(self.current_volume)
        else:
            self.progress_bar.set(0)
        self._refresh_scope_images()
        self.after(33, self.update_visuals)

    def toggle_system(self):
        if not self.is_running:
            env = self.environment
            self.is_running = True
            self.btn.configure(text="STOP VOICE", fg_color="#E74C3C")
            self.status_label.configure(text="STATUS: LIVE PROCESSING", text_color="#2ECC71")

            self._start_new_session_segment(env)

            self._audio_thread = threading.Thread(target=self.audio_thread, daemon=True)
            self._audio_thread.start()
        else:
            self.is_running = False
            self._hide_scope_tooltip()
            self.btn.configure(text="START LIVE VOICE", fg_color="#3498DB")
            self.status_label.configure(text="Status: Ready", text_color="white")
            if self._audio_thread is not None:
                self._audio_thread.join(timeout=4.0)
                self._audio_thread = None
            self._finalize_active_session()
            self._reset_visual_buffers()

    def _compute_display_scope_matrices(
        self,
        spec_matrix: np.ndarray | None = None,
        wave_matrix: np.ndarray | None = None,
        time_zoom: float | None = None,
        freq_zoom: float | None = None,
    ):
        tz = self.scope_time_zoom if time_zoom is None else time_zoom
        fz = self.scope_freq_zoom if freq_zoom is None else freq_zoom
        if spec_matrix is None or wave_matrix is None:
            with self._spec_lock:
                spec_matrix = self._spec_roll.copy()
                wave_matrix = self._wave_roll.copy()
        sc = self._freq_crop_spec(self._time_zoom_matrix(spec_matrix, tz), fz)
        wc = self._time_zoom_matrix(wave_matrix, tz)
        return sc, wc

    def render_scope_pil_pair(
        self,
        spec_w: int,
        spec_h: int,
        wave_w: int,
        wave_h: int,
        spec_matrix: np.ndarray | None = None,
        wave_matrix: np.ndarray | None = None,
        time_zoom: float | None = None,
        freq_zoom: float | None = None,
    ):
        sc, wc = self._compute_display_scope_matrices(
            spec_matrix, wave_matrix, time_zoom, freq_zoom
        )
        return self._scope_matrices_to_pil(sc, wc, spec_w, spec_h, wave_w, wave_h)

    def _scope_matrices_to_pil(
        self,
        sc: np.ndarray,
        wc: np.ndarray,
        spec_w: int,
        spec_h: int,
        wave_w: int,
        wave_h: int,
    ):
        rgb_s = self._db_matrix_to_rgb(sc)
        pil_s = Image.fromarray(rgb_s, mode="RGB").resize(
            (spec_w, spec_h), Image.Resampling.BILINEAR
        )
        pil_w = self._wave_matrix_to_pil_scope(wc, wave_w, wave_h, max_poly_points=32000)
        return pil_s, pil_w

    def session_matrices_to_pil(
        self,
        spec: np.ndarray,
        wave: np.ndarray,
        spec_h: int,
        wave_h: int,
        max_pixel_width: int = 9600,
        time_zoom: float = 1.0,
    ):
        """Full-session matrices → wide PIL images (time = all columns), for horizontal scroll."""
        if spec.size == 0:
            spec = np.full((self.SPEC_ROWS, 1), self._spec_fill_db, dtype=np.float32)
        if wave.size == 0:
            wave = np.zeros((self.WAVE_ROWS, 1), dtype=np.float32)
        n = spec.shape[1]
        rgb_s = self._db_matrix_to_rgb(spec)
        raw_w = rgb_s.shape[1]
        scale = min(max_pixel_width / max(raw_w, 1), 6.0)
        scale = max(scale, 320 / max(raw_w, 1))
        disp_w = int(max(120, min(max_pixel_width, round(raw_w * scale))))
        tz = max(float(time_zoom), 0.01)
        if tz < 1.0:
            stretched = int(round(disp_w / tz))
            floor_short = int(round(480 / tz))
            disp_w = min(max_pixel_width, max(stretched, floor_short, disp_w))
        pil_s = Image.fromarray(rgb_s, mode="RGB").resize(
            (disp_w, spec_h), Image.Resampling.BILINEAR
        )
        poly_cap = max(24000, min(80000, disp_w * 6))
        pil_w = self._wave_matrix_to_pil_scope(
            wave, disp_w, wave_h, max_poly_points=poly_cap
        )
        return pil_s, pil_w, n

    def _refresh_scope_images(self):
        sc, wc = self._compute_display_scope_matrices()
        self._tooltip_spec = sc.copy()
        self._tooltip_wave = wc.copy()
        h_crop = sc.shape[0]
        self._tooltip_hz_max = self.SPEC_MAX_HZ * (h_crop / float(self.SPEC_ROWS))
        wcols = sc.shape[1]
        dt = self.CHUNK / float(self.RATE)
        if self.scope_time_zoom >= 1.0:
            self._tooltip_span_s = wcols * dt
        else:
            self._tooltip_span_s = self.SPEC_COLS * dt

        cw = self.scope_plot_pixel_width(self.SPEC_IMG_W)
        self._tooltip_render_spec_w = cw
        self._tooltip_render_wave_w = cw
        pil_s, pil_w = self._scope_matrices_to_pil(
            sc,
            wc,
            cw,
            self.SPEC_IMG_H,
            cw,
            self.WAVE_IMG_H,
        )
        self._spec_canvas_ref = ImageTk.PhotoImage(pil_s)
        self._wave_canvas_ref = ImageTk.PhotoImage(pil_w)
        self.spec_canvas.delete("all")
        self.spec_canvas.create_image(0, 0, anchor=tk.NW, image=self._spec_canvas_ref)
        self.spec_canvas.configure(scrollregion=(0, 0, cw, self.SPEC_IMG_H))
        self.spec_canvas.xview_moveto(1.0)
        self.wave_canvas.delete("all")
        self.wave_canvas.create_image(0, 0, anchor=tk.NW, image=self._wave_canvas_ref)
        self.wave_canvas.configure(scrollregion=(0, 0, cw, self.WAVE_IMG_H))
        self.wave_canvas.xview_moveto(1.0)

    def _spectrogram_column_db(self, samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float64).reshape(-1)
        n = x.size
        if n < 16:
            return np.full(self.SPEC_ROWS, self._spec_fill_db, dtype=np.float32)
        w = np.hanning(n)
        spec = np.abs(np.fft.rfft(x * w))
        freqs = np.fft.rfftfreq(n, 1.0 / self.RATE)
        cap = np.searchsorted(freqs, self.SPEC_MAX_HZ, side="right")
        cap = max(cap, 2)
        spec = spec[:cap]
        db = 20.0 * np.log10(spec + 1e-10)
        src_x = np.linspace(0.0, 1.0, len(db))
        tgt_x = np.linspace(0.0, 1.0, self.SPEC_ROWS)
        col = np.interp(tgt_x, src_x, db).astype(np.float32)
        return col

    def _db_matrix_to_rgb(self, db_matrix: np.ndarray) -> np.ndarray:
        d = np.flipud(db_matrix)
        d_min, d_max = -72.0, -6.0
        t = (d - d_min) / (d_max - d_min + 1e-9)
        t = np.clip(t, 0.0, 1.0)
        r = (18.0 + t * (52.0 - 18.0) + t * t * 180.0).astype(np.uint8)
        g = (22.0 + t * (152.0 - 22.0) + t * t * 60.0).astype(np.uint8)
        b = (30.0 + t * (219.0 - 30.0)).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)

    def _waveform_column_normalized(self, samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float64).reshape(-1)
        n = x.size
        if n < 2:
            return np.zeros(self.WAVE_ROWS, dtype=np.float32)
        ix = np.linspace(0, n - 1, self.WAVE_ROWS).astype(np.int64)
        col = x[ix].astype(np.float32)
        peak = float(np.max(np.abs(col)) + 1e-6)
        col = col / peak
        return col

    def _wave_matrix_to_pil_scope(
        self,
        wave_matrix: np.ndarray,
        out_w: int,
        out_h: int,
        max_poly_points: int = 16000,
    ) -> Image.Image:
        """Oscilloscope-style waveform: time → horizontally, amplitude vertically, blue on white."""
        out_w = max(1, int(out_w))
        out_h = max(1, int(out_h))
        im = Image.new("RGB", (out_w, out_h), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        H, W = wave_matrix.shape
        if W < 1 or H < 1:
            return im

        wm = np.clip(wave_matrix.astype(np.float64), -1.0, 1.0)
        peak = float(np.max(np.abs(wm)) + 1e-9)
        wm = wm / peak

        total = W * H
        if total <= 1:
            return im

        n_pts = min(total, max(2, max_poly_points))
        flat_idx = np.linspace(0, total - 1, n_pts).astype(np.int64)
        c_idx = flat_idx // H
        r_idx = flat_idx % H
        xs = (flat_idx / max(total - 1, 1)) * (out_w - 1)
        cy = (out_h - 1) / 2.0
        margin = max(2.0, out_h * 0.06)
        y_scale = max(1.0, out_h / 2.0 - margin)
        ys = cy - wm[r_idx, c_idx] * y_scale

        cy_i = int(round(cy))
        draw.line([(0, cy_i), (out_w - 1, cy_i)], fill=(220, 225, 232), width=1)

        pts = list(
            zip(
                np.round(xs).astype(np.int32).clip(0, out_w - 1),
                np.round(ys).astype(np.int32).clip(0, out_h - 1),
            )
        )
        if len(pts) >= 2:
            draw.line(pts, fill=(52, 152, 219), width=1)
        return im

    @staticmethod
    def _ensure_chunk_samples(samples, chunk: int):
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size < chunk:
            return np.pad(arr, (0, chunk - arr.size))
        if arr.size > chunk:
            return arr[:chunk].copy()
        return arr

    def _build_deep_cave_body_stack(self):
        fx_stack = [
            HighpassFilter(cutoff_frequency_hz=75.0),
            Compressor(threshold_db=-22.0, ratio=2.0),
            LowShelfFilter(cutoff_frequency_hz=190.0, gain_db=5.0),
            LowShelfFilter(cutoff_frequency_hz=340.0, gain_db=-2.0),
            PeakFilter(cutoff_frequency_hz=1100.0, gain_db=-2.0, q=0.85),
            HighShelfFilter(cutoff_frequency_hz=3200.0, gain_db=-5.5),
            Delay(delay_seconds=0.2, feedback=0.34, mix=0.17),
            Reverb(
                room_size=0.72,
                damping=0.35,
                wet_level=0.07,
                dry_level=0.93,
                width=1.0,
            ),
            Gain(gain_db=-1.5),
            Limiter(threshold_db=-4.5),
        ]
        return fx_stack

    def _build_fx_stack(self):
        fx_stack = []
        if self.environment == "Deep Cave":
            return self._build_deep_cave_body_stack()
        fx_stack.extend([
            LowShelfFilter(cutoff_frequency_hz=150, gain_db=-10.0),
            Compressor(threshold_db=-20, ratio=4.0),
        ])
        if self.environment == "Studio Room":
            fx_stack.append(Reverb(room_size=0.15, damping=0.8, wet_level=0.15))
        elif self.environment == "Concert Hall":
            fx_stack.append(Reverb(room_size=0.7, damping=0.3, wet_level=0.4))
        if self.echo_enabled:
            fx_stack.append(Delay(delay_seconds=0.3, feedback=0.4, mix=0.3))
        fx_stack.extend([
            Gain(gain_db=6.0),
            Limiter(threshold_db=-0.5),
        ])
        return fx_stack

    def _fx_stack_key(self):
        if self.environment == "Deep Cave":
            return ("Deep Cave",)
        return (self.environment, self.echo_enabled)

    def audio_thread(self):
        try:
            
            stream_out = self.p.open(format=pyaudio.paFloat32, channels=1, rate=self.RATE, output=True, frames_per_buffer=self.CHUNK)
        except Exception as e:
            print(f"Hardware Error: {e}")
            return

        board = None
        last_key = None
        reset_board = True

        while self.is_running:
            try:
                stack_key = self._fx_stack_key()
                if board is None or stack_key != last_key:
                    last_key = stack_key
                    reset_board = True
                    board = Pedalboard(self._build_fx_stack())

                data = self.ser.read(self.CHUNK)

                # Convert uint8 → float32 (-1 to 1)
                audio_data = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
                audio_data = (audio_data - 128) / 128.0

                audio_data = np.ascontiguousarray(audio_data)

                processed = board(
                    audio_data,
                    self.RATE,
                    buffer_size=self.CHUNK,
                    reset=reset_board,
                )

                reset_board = False
                processed = self._ensure_chunk_samples(processed, self.CHUNK)

                rms = np.sqrt(np.mean(processed**2))
                self.current_volume = min(rms * 12, 1.0) if rms > 0.005 else 0

                col_spec = self._spectrogram_column_db(processed)
                col_wave = self._waveform_column_normalized(processed)
                with self._spec_lock:
                    self._spec_roll[:, :-1] = self._spec_roll[:, 1:]
                    self._spec_roll[:, -1] = col_spec
                    self._wave_roll[:, :-1] = self._wave_roll[:, 1:]
                    self._wave_roll[:, -1] = col_wave
                    if self._session_snap_idx is not None:
                        self._session_spec_cols.append(col_spec.copy())
                        self._session_wave_cols.append(col_wave.copy())

                stream_out.write(processed.tobytes())
            except Exception as e:
                print(f"DSP Error: {e}")
                break
        
        self.ser.close()
        stream_out.stop_stream()
        stream_out.close()


class SnapshotSessionWindow(ctk.CTkToplevel):
    """Session snapshot: horizontal scroll across full recorded spectrogram + waveform."""

    def __init__(self, master: VoxModMaster, snapshot: dict):
        super().__init__(master)
        self.master_app = master
        self.snapshot = snapshot
        self.local_time_zoom = 1.0
        self.local_freq_zoom = 1.0
        self._snap_tip_win: tk.Toplevel | None = None
        self._snap_tip_label: tk.Label | None = None
        self._snap_tip_after_id = None
        self._snap_tip_poll_id = None
        self._snap_hover_kind: str | None = None
        self._snap_hover_widget: tk.Widget | None = None
        self._snap_tooltip_sc: np.ndarray | None = None
        self._snap_tooltip_wc: np.ndarray | None = None
        self._snap_hz_max: float = master.SPEC_MAX_HZ
        self._snap_span_s: float = 0.0
        self._snap_spec_img_w = 1
        self._snap_wave_img_w = 1
        self._snap_spec_draw_h = 240
        self._snap_wave_draw_h = 130
        self._snap_spec_cv: tk.Canvas | None = None
        self._snap_wave_cv: tk.Canvas | None = None
        self._avg_spec_hover_meta: dict | None = None
        self._avg_spec_canvas: tk.Canvas | None = None
        self._avg_spec_photo = None
        self.title("Session snapshot & spectrum")
        self.geometry("780x900")
        self.minsize(680, 640)
        self.bind("<Destroy>", self._snap_on_destroy)

        env = snapshot.get("environment", "—")
        dur = float(snapshot.get("duration_sec", 0.0))
        ncols = int(snapshot["spec"].shape[1]) if snapshot["spec"].size else 0
        if not snapshot.get("finalized") and ncols == 0:
            detail = "Preview (no columns yet)"
        elif not snapshot.get("finalized"):
            detail = f"Preview while recording · {ncols} columns so far"
        else:
            detail = f"Session duration: {dur:.2f} s · {ncols} time steps"

        ctk.CTkLabel(
            self,
            text=f"Environment: {env}\n{detail}\nUse the horizontal scrollbars to move through the session.",
            font=("Arial", 13, "bold"),
            justify="left",
            anchor="w",
            wraplength=720,
        ).pack(pady=(14, 8), padx=16, anchor="w")

        zf = ctk.CTkFrame(self, fg_color="transparent")
        zf.pack(fill="x", padx=16, pady=(0, 6))
        ctk.CTkLabel(zf, text="Detail zoom (spectrogram):", font=("Arial", 10, "bold")).pack(
            side="left", padx=(0, 8)
        )
        ctk.CTkLabel(zf, text="Time", font=("Arial", 10)).pack(side="left", padx=(0, 4))
        self._snap_tz = ctk.CTkOptionMenu(
            zf,
            values=master._zoom_choice_labels(master.TIME_ZOOM_CHOICES),
            width=72,
            command=self._on_snap_time_pick,
        )
        self._snap_tz.set("×1")
        self._snap_tz.pack(side="left", padx=2)
        ctk.CTkLabel(zf, text="Freq", font=("Arial", 10)).pack(side="left", padx=(10, 4))
        self._snap_fz = ctk.CTkOptionMenu(
            zf,
            values=master._zoom_choice_labels(master.FREQ_ZOOM_CHOICES),
            width=72,
            command=self._on_snap_freq_pick,
        )
        self._snap_fz.set("×1")
        self._snap_fz.pack(side="left", padx=2)

        self._spec_photo = None
        self._wave_photo = None

        outer = ctk.CTkFrame(self, fg_color="transparent")
        outer.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        hdr_s = ctk.CTkFrame(outer, fg_color="transparent")
        hdr_s.pack(fill="x", padx=4)
        ctk.CTkLabel(
            hdr_s, text="Spectrogram (full session)", font=("Arial", 11, "bold")
        ).pack(side="left")
        self._snap_spec_readout = ctk.CTkLabel(
            hdr_s,
            text="—",
            font=("Arial", 10),
            text_color="gray",
            anchor="w",
        )
        self._snap_spec_readout.pack(side="left", padx=(12, 0), fill="x", expand=True)

        self._spec_host = ctk.CTkFrame(outer, fg_color=("gray88", "gray18"))
        self._spec_host.pack(fill="x", pady=(2, 10))

        hdr_w = ctk.CTkFrame(outer, fg_color="transparent")
        hdr_w.pack(fill="x", padx=4)
        ctk.CTkLabel(
            hdr_w, text="Waveform (full session)", font=("Arial", 11, "bold")
        ).pack(side="left")
        self._snap_wave_readout = ctk.CTkLabel(
            hdr_w,
            text="—",
            font=("Arial", 10),
            text_color="gray",
            anchor="w",
        )
        self._snap_wave_readout.pack(side="left", padx=(12, 0), fill="x", expand=True)

        self._wave_host = ctk.CTkFrame(outer, fg_color=("gray88", "gray18"))
        self._wave_host.pack(fill="x", pady=(2, 8))

        ctk.CTkLabel(
            outer,
            text="Average spectrum (whole session)",
            font=("Arial", 11, "bold"),
        ).pack(anchor="w", padx=4, pady=(8, 2))

        spec_arr = snapshot["spec"]
        self._spectrum_session_spec = (
            np.asarray(spec_arr, dtype=np.float32).copy()
            if spec_arr.size
            else spec_arr
        )

        self._spectrum_img_host = ctk.CTkFrame(outer, fg_color="transparent")
        self._spectrum_img_host.pack(fill="x", padx=4, pady=(2, 4))

        self._spectrum_summary_label = ctk.CTkLabel(
            outer,
            text="",
            font=("Consolas", 11),
            justify="left",
            anchor="w",
            wraplength=700,
        )
        self._spectrum_summary_label.pack(fill="x", padx=8, pady=(2, 6))

        self._spectrum_details_label = ctk.CTkLabel(
            outer,
            text="",
            font=("Arial", 10),
            justify="left",
            anchor="w",
            text_color="gray",
            wraplength=700,
        )
        self._spectrum_details_label.pack(fill="x", padx=8, pady=(0, 10))

        self._snap_spec_resize_after_id = None
        self._last_avg_spec_w = -1
        self.bind("<Configure>", self._schedule_snap_spectrum_resize)

        ctk.CTkButton(outer, text="Close", command=self.destroy).pack(pady=(0, 12))

        self._redraw_scroll_views()
        self.after(100, self._apply_snap_average_spectrum)

    def _snap_on_destroy(self, event):
        if event.widget is not self:
            return
        self._hide_snap_tooltip()
        if self._snap_spec_resize_after_id is not None:
            try:
                self.after_cancel(self._snap_spec_resize_after_id)
            except Exception:
                pass
            self._snap_spec_resize_after_id = None

    def _schedule_snap_spectrum_resize(self, event):
        if event.widget is not self:
            return
        if self._snap_spec_resize_after_id is not None:
            try:
                self.after_cancel(self._snap_spec_resize_after_id)
            except Exception:
                pass
        self._snap_spec_resize_after_id = self.after(120, self._apply_snap_average_spectrum)

    def _apply_snap_average_spectrum(self):
        self._snap_spec_resize_after_id = None
        if not self.winfo_exists():
            return
        try:
            hw = int(self._spectrum_img_host.winfo_width())
        except tk.TclError:
            return
        inner = max(280, min(1680, hw - 8))
        if inner < 100:
            return
        if abs(inner - self._last_avg_spec_w) < 12 and self._avg_spec_canvas is not None:
            return
        self._last_avg_spec_w = inner
        plot_h = max(110, min(300, int(inner * 0.22)))
        if self._snap_hover_kind == "avg":
            self._hide_snap_tooltip()
        env = str(self.snapshot.get("environment", "—"))
        dur = float(self.snapshot.get("duration_sec", 0.0))
        ncols = (
            int(self._spectrum_session_spec.shape[1])
            if self._spectrum_session_spec.size
            else 0
        )
        chunk_ms = self.master_app.CHUNK / float(self.master_app.RATE) * 1000.0
        (
            curve_img,
            summary,
            hover_meta,
            details_text,
        ) = SnapshotSessionWindow._spectrum_curve_and_summary(
            self._spectrum_session_spec,
            self.master_app.SPEC_ROWS,
            self.master_app.SPEC_MAX_HZ,
            plot_w=inner,
            plot_h=plot_h,
            environment=env,
            duration_sec=dur,
            n_columns=ncols,
            chunk_ms=chunk_ms,
            chunk_samples=self.master_app.CHUNK,
            sample_rate=self.master_app.RATE,
        )
        self._avg_spec_hover_meta = hover_meta
        for c in self._spectrum_img_host.winfo_children():
            c.destroy()
        self._avg_spec_canvas = tk.Canvas(
            self._spectrum_img_host,
            width=inner,
            height=plot_h,
            highlightthickness=0,
            bg="#0f1419",
        )
        self._avg_spec_canvas.pack(fill=tk.X)
        self._avg_spec_photo = ImageTk.PhotoImage(curve_img)
        self._avg_spec_canvas.create_image(0, 0, anchor=tk.NW, image=self._avg_spec_photo)
        self._avg_spec_canvas.bind("<Motion>", self._on_avg_spec_motion)
        self._avg_spec_canvas.bind("<Leave>", self._on_avg_spec_leave)
        try:
            self._spectrum_summary_label.configure(text=summary)
            self._spectrum_details_label.configure(text=details_text)
            wwin = max(280, int(self.winfo_width()) - 36)
            self._spectrum_summary_label.configure(wraplength=wwin)
            self._spectrum_details_label.configure(wraplength=wwin)
        except Exception:
            pass

    def _on_avg_spec_motion(self, event):
        self._snap_hover_kind = "avg"
        self._snap_hover_widget = event.widget
        self._schedule_snap_tooltip("avg", event)

    def _on_avg_spec_leave(self, _event=None):
        if self._snap_hover_kind == "avg":
            self._hide_snap_tooltip()

    def _on_snap_canvas_leave(self, kind: str):
        self._hide_snap_tooltip()
        try:
            if kind == "spec":
                self._snap_spec_readout.configure(
                    text="Hover spectrogram — Hz · dB · time  (also see tooltip)"
                )
            else:
                self._snap_wave_readout.configure(
                    text="Hover waveform — time · amplitude  (also see tooltip)"
                )
        except Exception:
            pass

    def _cancel_snap_tip_poll(self):
        if self._snap_tip_poll_id is not None:
            try:
                self.after_cancel(self._snap_tip_poll_id)
            except Exception:
                pass
            self._snap_tip_poll_id = None

    def _hide_snap_tooltip(self):
        self._cancel_snap_tip_poll()
        self._snap_hover_kind = None
        self._snap_hover_widget = None
        if self._snap_tip_after_id is not None:
            try:
                self.after_cancel(self._snap_tip_after_id)
            except Exception:
                pass
            self._snap_tip_after_id = None
        if self._snap_tip_win is not None:
            try:
                self._snap_tip_win.withdraw()
            except Exception:
                pass

    def _ensure_snap_tip_window(self):
        if self._snap_tip_win is not None:
            return
        self._snap_tip_win = tk.Toplevel(self)
        self._snap_tip_win.wm_overrideredirect(True)
        try:
            self._snap_tip_win.attributes("-topmost", True)
        except Exception:
            pass
        self._snap_tip_label = tk.Label(
            self._snap_tip_win,
            text="",
            bg="#1e2a35",
            fg="#ecf0f1",
            font=("Segoe UI", 9),
            justify=tk.LEFT,
            padx=8,
            pady=6,
        )
        self._snap_tip_label.pack()
        self._snap_tip_win.withdraw()

    def _schedule_snap_tip_poll(self):
        self._cancel_snap_tip_poll()
        self._snap_tip_poll_id = self.after(75, self._snap_tip_poll_refresh)

    def _snap_tip_poll_refresh(self):
        self._snap_tip_poll_id = None
        kind = self._snap_hover_kind
        wdg = self._snap_hover_widget
        if not kind or wdg is None:
            return
        try:
            if not wdg.winfo_exists():
                return
        except Exception:
            return
        px, py = self.winfo_pointerx(), self.winfo_pointery()
        rx, ry = wdg.winfo_rootx(), wdg.winfo_rooty()
        rw, rh = wdg.winfo_width(), wdg.winfo_height()
        if px < rx or px >= rx + rw or py < ry or py >= ry + rh:
            return
        ev = type(
            "Ev",
            (),
            {
                "x": px - rx,
                "y": py - ry,
                "widget": wdg,
                "x_root": px,
                "y_root": py,
            },
        )()
        self._update_snap_tooltip(kind, ev)
        self._schedule_snap_tip_poll()

    def _schedule_snap_tooltip(self, kind: str, event):
        if self._snap_tip_after_id is not None:
            try:
                self.after_cancel(self._snap_tip_after_id)
            except Exception:
                pass
        self._snap_tip_after_id = self.after(
            35, lambda k=kind, ev=event: self._update_snap_tooltip(k, ev)
        )

    def _update_snap_tooltip(self, kind: str, event):
        self._snap_tip_after_id = None
        if kind == "spec" and self._snap_tooltip_sc is None:
            return
        if kind == "wave" and self._snap_tooltip_wc is None:
            return
        if kind == "avg":
            meta = self._avg_spec_hover_meta
            if not meta:
                return
            wx = getattr(event, "x", 0)
            wy = getattr(event, "y", 0)
            wdg = event.widget
            mean_db = meta["mean_db"]
            hz = meta["hz"]
            mn, mx = float(meta["mn"]), float(meta["mx"])
            px0 = int(meta["plot_x0"])
            px1 = int(meta["plot_x1"])
            py0 = int(meta["plot_y0"])
            py1 = int(meta["plot_y1"])
            nbin = int(mean_db.shape[0])
            ix = int(np.clip(wdg.canvasx(wx), 0, wdg.winfo_width() - 1))
            iy = int(np.clip(wdg.canvasy(wy), 0, wdg.winfo_height() - 1))
            if nbin < 1 or ix < px0 or ix > px1 or iy < py0 or iy > py1:
                if self._snap_tip_win is not None:
                    try:
                        self._snap_tip_win.withdraw()
                    except Exception:
                        pass
                return
            frac = (ix - px0) / max(px1 - px0, 1)
            bi = int(np.clip(round(frac * (nbin - 1)), 0, nbin - 1))
            f_hz = float(hz[bi])
            db = float(mean_db[bi])
            tip = "\n".join(
                [
                    "Average spectrum (session mean)",
                    "",
                    f"Frequency: {f_hz:.0f} Hz",
                    f"Mean level (this session): {db:.1f} dB",
                    f"Session range: {mn:.1f} … {mx:.1f} dB (all bins)",
                ]
            )
            self._ensure_snap_tip_window()
            if self._snap_tip_label is not None:
                self._snap_tip_label.configure(text=tip)
            try:
                xr = event.x_root + 14
                yr = event.y_root + 14
                self._snap_tip_win.geometry(f"+{xr}+{yr}")
                self._snap_tip_win.deiconify()
            except Exception:
                pass
            self._schedule_snap_tip_poll()
            return

        wx = getattr(event, "x", 0)
        wy = getattr(event, "y", 0)
        wdg = event.widget
        try:
            lw = wdg.winfo_width()
            lh = wdg.winfo_height()
        except Exception:
            return
        if lw < 4 or lh < 4:
            return

        dt = self.master_app.CHUNK / float(self.master_app.RATE)
        span = float(self._snap_span_s) if self._snap_span_s > 0 else dt

        if kind == "spec":
            sc = self._snap_tooltip_sc
            h, w = sc.shape
            hz_max = float(self._snap_hz_max)
            img_w = max(1, int(self._snap_spec_img_w))
            draw_h = max(1, int(self._snap_spec_draw_h))
            ix = int(np.clip(wdg.canvasx(wx), 0, img_w - 1))
            iy = int(np.clip(wdg.canvasy(wy), 0, draw_h - 1))
            col = int(np.clip(round(ix / max(img_w - 1, 1) * (w - 1)), 0, w - 1))
            frac_y = iy / max(draw_h - 1, 1)
            rsi = int(np.clip(round((h - 1) * (1.0 - frac_y)), 0, h - 1))
            dbv = float(sc[rsi, col])
            hz = (rsi + 0.5) / max(h, 1) * hz_max
            t_cent = (col + 0.5) / max(w, 1) * span
            readout = (
                f"{hz:.0f} Hz  ·  {dbv:.1f} dB  ·  t = {t_cent * 1000:.1f} ms "
                f"(view ≈ {span:.2f} s)"
            )
            self._snap_spec_readout.configure(text=readout)
            tip = "\n".join(
                [
                    "Session snapshot (under cursor)",
                    "",
                    f"Frequency: {hz:.0f} Hz  (0–{hz_max:.0f} Hz in view)",
                    f"Time in view: {t_cent * 1000:.1f} ms  (span ≈ {span:.2f} s)",
                    f"Level: {dbv:.1f} dB",
                ]
            )
        else:
            wc = self._snap_tooltip_wc
            H, Wc = wc.shape
            img_w = max(1, int(self._snap_wave_img_w))
            ix = int(np.clip(wdg.canvasx(wx), 0, img_w - 1))
            fx = ix / max(img_w - 1, 1)
            npts = max(H * Wc, 1)
            k = int(np.clip(round(fx * (npts - 1)), 0, npts - 1))
            c = k // H
            r = k % H
            amp = float(wc[r, c])
            t_cent = (k + 0.5) / max(npts, 1) * span
            readout = (
                f"t = {t_cent * 1000:.1f} ms  ·  amp = {amp:+.3f}  "
                f"(view ≈ {span:.2f} s)"
            )
            self._snap_wave_readout.configure(text=readout)
            tip = "\n".join(
                [
                    "Session snapshot (under cursor)",
                    "",
                    f"Time along trace: {t_cent * 1000:.1f} ms  (span ≈ {span:.2f} s)",
                    f"Norm. amplitude: {amp:+.3f}  (peak-norm. per chunk)",
                ]
            )

        self._ensure_snap_tip_window()
        if self._snap_tip_label is not None:
            self._snap_tip_label.configure(text=tip)
        try:
            xr = event.x_root + 14
            yr = event.y_root + 14
            self._snap_tip_win.geometry(f"+{xr}+{yr}")
            self._snap_tip_win.deiconify()
        except Exception:
            pass
        self._schedule_snap_tip_poll()

    def _on_snap_time_pick(self, label: str):
        self.local_time_zoom = self.master_app._parse_zoom_menu(
            label, self.master_app.TIME_ZOOM_CHOICES
        )
        self._snap_tz.set(f"×{self.local_time_zoom:g}")
        self._redraw_scroll_views()

    def _on_snap_freq_pick(self, label: str):
        self.local_freq_zoom = self.master_app._parse_zoom_menu(
            label, self.master_app.FREQ_ZOOM_CHOICES
        )
        self._snap_fz.set(f"×{self.local_freq_zoom:g}")
        self._redraw_scroll_views()

    def _redraw_scroll_views(self):
        self._hide_snap_tooltip()
        for w in (self._spec_host, self._wave_host):
            for child in w.winfo_children():
                child.destroy()

        spec = self.snapshot["spec"]
        wave = self.snapshot["wave"]
        sc, wc = self.master_app._compute_display_scope_matrices(
            spec, wave, self.local_time_zoom, self.local_freq_zoom
        )

        self._snap_tooltip_sc = sc.copy()
        self._snap_tooltip_wc = wc.copy()
        h_crop = sc.shape[0]
        self._snap_hz_max = self.master_app.SPEC_MAX_HZ * (
            h_crop / float(self.master_app.SPEC_ROWS)
        )
        wcols = sc.shape[1]
        full_n = max(int(spec.shape[1]), 1)
        dt = self.master_app.CHUNK / float(self.master_app.RATE)
        if self.local_time_zoom >= 1.0:
            self._snap_span_s = wcols * dt
        else:
            self._snap_span_s = full_n * dt

        pil_s, pil_w, _n = self.master_app.session_matrices_to_pil(
            sc,
            wc,
            spec_h=300,
            wave_h=168,
            time_zoom=self.local_time_zoom,
        )

        self._snap_spec_img_w = pil_s.width
        self._snap_wave_img_w = pil_w.width
        self._snap_spec_draw_h = pil_s.height
        self._snap_wave_draw_h = pil_w.height
        h_spec_cv = pil_s.height + 8
        h_wave_cv = pil_w.height + 8

        self._spec_photo = ImageTk.PhotoImage(pil_s)
        self._wave_photo = ImageTk.PhotoImage(pil_w)

        def build_row(
            host,
            img_tk,
            img_pil,
            h_canvas: int,
            canvas_bg: str,
            kind: str,
        ) -> tk.Canvas:
            cv = tk.Canvas(
                host,
                height=h_canvas,
                highlightthickness=0,
                bg=canvas_bg,
            )
            sb = ttk.Scrollbar(host, orient=tk.HORIZONTAL, command=cv.xview)
            cv.configure(xscrollcommand=sb.set)
            cv.pack(side=tk.TOP, fill=tk.X, expand=True)
            sb.pack(side=tk.BOTTOM, fill=tk.X)
            cv.create_image(0, 0, anchor=tk.NW, image=img_tk)
            cv.configure(scrollregion=(0, 0, img_pil.width, img_pil.height))

            def motion(e, k=kind):
                self._snap_hover_kind = k
                self._snap_hover_widget = e.widget
                self._schedule_snap_tooltip(k, e)

            cv.bind("<Motion>", motion)
            cv.bind("<Leave>", lambda _e, k=kind: self._on_snap_canvas_leave(k))
            return cv

        self._snap_spec_cv = build_row(
            self._spec_host, self._spec_photo, pil_s, h_spec_cv, "#0f1419", "spec"
        )
        self._snap_wave_cv = build_row(
            self._wave_host, self._wave_photo, pil_w, h_wave_cv, "#ffffff", "wave"
        )
        self._snap_spec_readout.configure(
            text="Hover spectrogram — Hz · dB · time  (also see tooltip)"
        )
        self._snap_wave_readout.configure(
            text="Hover waveform — time · amplitude  (also see tooltip)"
        )

    @staticmethod
    def _spectrum_curve_and_summary(
        spec: np.ndarray,
        n_rows: int,
        max_hz: float,
        plot_w: int = 640,
        plot_h: int = 140,
        *,
        environment: str = "—",
        duration_sec: float = 0.0,
        n_columns: int = 0,
        chunk_ms: float = 0.0,
        chunk_samples: int = 0,
        sample_rate: int = 0,
    ):
        w = max(120, int(plot_w))
        h = max(80, int(plot_h))
        if spec.size == 0:
            im = Image.new("RGB", (w, h), (15, 20, 28))
            empty_details = (
                "Hz / dB / ms: When there is no spectrogram data, averages and timings are undefined. "
                "Start a live session to record columns; each column is one FFT hop in ms."
            )
            return im, "No spectrum data in this session.", None, empty_details

        mean_db = np.mean(spec, axis=1).astype(np.float32, copy=False)
        hz = np.linspace(0.0, max_hz, mean_db.size, endpoint=True)
        mn, mx = float(np.min(mean_db)), float(np.max(mean_db))
        span = max(mx - mn, 1e-3)

        im = Image.new("RGB", (w, h), (15, 20, 28))
        draw = ImageDraw.Draw(im)
        margin_l, margin_r, margin_t, margin_b = 44, 12, 10, 22
        plot_x0 = margin_l
        plot_x1 = w - margin_r
        plot_y0 = margin_t
        plot_y1 = h - margin_b
        pw = max(1, plot_x1 - plot_x0)
        ph = max(1, plot_y1 - plot_y0)

        pts = []
        for i, dbv in enumerate(mean_db):
            x = int(plot_x0 + i * pw / max(len(mean_db) - 1, 1))
            t = (dbv - mn) / span
            y = int(plot_y0 + ph * (1.0 - t))
            pts.append((x, y))
        line_w = max(1, min(4, w // 350))
        if len(pts) > 1:
            draw.line(pts, fill=(52, 152, 219), width=line_w)

        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        label_fill = (160, 170, 185)
        if font:
            draw.text((plot_x0, h - 18), "0 Hz", fill=label_fill, font=font)
            draw.text((plot_x1 - 52, h - 18), f"{max_hz / 1000:.0f} kHz", fill=label_fill, font=font)
            draw.text((4, plot_y0), "dB", fill=label_fill, font=font)
        else:
            draw.text((plot_x0, h - 16), "0 Hz", fill=label_fill)
            draw.text((plot_x1 - 40, h - 16), f"{max_hz / 1000:.0f}k", fill=label_fill)

        peaks = []
        arr = mean_db.copy()
        for i in range(2, len(arr) - 2):
            if arr[i] == np.max(arr[i - 2 : i + 3]) and arr[i] > mn + 0.15 * span:
                peaks.append((float(hz[i]), float(arr[i])))
        peaks.sort(key=lambda p: p[1], reverse=True)
        top = peaks[:6]
        lines = [
            f"Environment: {environment}",
            f"Duration: {duration_sec:.2f} s  ·  Spectrogram columns: {n_columns}",
            f"Column spacing: {chunk_ms:.1f} ms  ({chunk_samples} samples @ {sample_rate} Hz)",
            f"Bins: {mean_db.size} (0–{max_hz:.0f} Hz)  ·  Mean spectrum min…max: {mn:.1f} … {mx:.1f} dB",
            "Peaks (Hz, mean dB):",
        ]
        if not top:
            lines.append("  (none prominent)")
        else:
            for fhz, dbv in top:
                lines.append(f"  {fhz:7.1f} Hz   {dbv:6.1f} dB")

        n_bins = int(mean_db.size)
        hz_per_bin = max_hz / max(n_bins - 1, 1)
        session_ms = duration_sec * 1000.0
        col_ms = chunk_ms
        details_lines = [
            "How Hz, dB, milliseconds, and session data relate",
            f"• Hz (frequency): The curve has {n_bins} points, one per spectrogram row. They span "
            f"0 to {max_hz:.0f} Hz (~{hz_per_bin:.1f} Hz between adjacent bins). "
            "Each row matches the same frequency mapping used in the live spectrogram.",
            "• dB (level): For each audio chunk, the app applies a windowed FFT, takes magnitude, "
            "and stores 20 * log10(magnitude) in dB (per bin). The average spectrum is the mean of "
            f"those dB values across all {n_columns} time columns for each frequency row.",
            f"• ms (time): Total session length is about {session_ms:.0f} ms ({duration_sec:.2f} s) "
            f"from {n_columns} columns × {col_ms:.2f} ms per column (one column per "
            f"{chunk_samples}-sample chunk at {sample_rate} Hz).",
            f"• Graph vs numbers: The plot rescales vertically between this session’s mean-spectrum "
            f"minimum ({mn:.1f} dB) and maximum ({mx:.1f} dB) so the shape is visible. The table "
            "above and hover tooltips use the same raw mean dB values, not the rescaled drawing.",
        ]
        details_text = "\n".join(details_lines)

        hover_meta = {
            "mean_db": mean_db,
            "hz": hz.astype(np.float32, copy=False),
            "mn": mn,
            "mx": mx,
            "plot_x0": plot_x0,
            "plot_x1": plot_x1,
            "plot_y0": plot_y0,
            "plot_y1": plot_y1,
            "max_hz": float(max_hz),
        }

        return im, "\n".join(lines), hover_meta, details_text


if __name__ == "__main__":
    app = VoxModMaster()
    app.mainloop()
