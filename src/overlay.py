import argparse
import html
import math
import os
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path

import ctranslate2
import numpy as np
import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import resample_poly

# 1. Audio & Streaming Defaults (tuned to eliminate 2000 ms spikes)
WHISPER_SAMPLE_RATE = 16000
BLOCK_MS = 100

PRE_ROLL_S = 0.30            # Audio kept before speech onset so first syllables aren't clipped
MIN_WINDOW_S = 0.60          # Emit first live draft after 0.6s of speech
MIN_NEW_AUDIO_S = 0.30       # Minimum new audio before triggering next live pass
SILENCE_COMMIT_S = 0.75      # Pause duration that commits the live draft and resets the window
SLIDE_THRESHOLD_S = 4.5      # Slide sooner so Whisper's decoder stays short and fast
KEEP_TAIL_S = 1.2            # Audio overlap kept across slides to prevent clipped boundary words
MAX_DISPLAY_CHARS = 240      # Rolling closed-caption viewport length
DEFAULT_CPU_THREADS = max(1, (os.cpu_count() or 4) // 2)

# Accessible caption colour presets (PDD Primary Objective 5)
COLOR_THEMES = [
    ("White", "#F8FAFC", "#93C5FD"),
    ("Yellow", "#FDE047", "#FEF08A"),
    ("Green", "#4ADE80", "#BBF7D0"),
    ("Cyan", "#22D3EE", "#A5F3FC"),
]


def resolve_default_model_dir() -> Path:
    """Locate the offline CTranslate2 model folder both in dev and packaged PyInstaller .exe builds."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidate = exe_dir / "models" / "whisper-small-celtic-ct2"
        if candidate.exists():
            return candidate
    return Path("models/whisper-small-celtic-ct2")


def resample_to_16k(audio_mono: np.ndarray, native_rate: int) -> np.ndarray:
    """Resample mono float32 audio from Windows output rate (44.1/48kHz) to 16kHz."""
    if native_rate == WHISPER_SAMPLE_RATE:
        return audio_mono.astype(np.float32, copy=False)
    gcd = math.gcd(WHISPER_SAMPLE_RATE, native_rate)
    return resample_poly(
        audio_mono, WHISPER_SAMPLE_RATE // gcd, native_rate // gcd
    ).astype(np.float32)


def _norm_token(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def strip_overlap(committed: str, draft: str, max_overlap_words: int = 8) -> str:
    """Remove duplicated boundary words caused by the 1.2s rolling audio overlap."""
    draft_words = draft.strip().split()
    if not committed.strip() or not draft_words:
        return draft.strip()

    committed_words = committed.strip().split()
    c_norm = [_norm_token(w) for w in committed_words[-max_overlap_words:]]
    d_norm = [_norm_token(w) for w in draft_words[:max_overlap_words]]

    max_k = min(len(c_norm), len(d_norm))
    overlap = 0
    for k in range(max_k, 0, -1):
        if c_norm[-k:] == d_norm[:k] and any(c_norm[-k:]):
            overlap = k
            break

    return " ".join(draft_words[overlap:]).strip()


def append_rolling_text(existing: str, addition: str, max_chars: int = MAX_DISPLAY_CHARS) -> str:
    """Append newly committed words and trim oldest words cleanly at a space boundary."""
    addition = addition.strip()
    if not addition:
        return existing
    combined = f"{existing} {addition}".strip() if existing else addition
    if len(combined) <= max_chars:
        return combined
    trimmed = combined[-max_chars:]
    first_space = trimmed.find(" ")
    if first_space != -1:
        trimmed = trimmed[first_space + 1 :]
    return trimmed.strip()


def get_loopback_devices() -> tuple[list[dict], int | None]:
    """Return all Windows WASAPI loopback devices and the default loopback index."""
    devices = []
    default_index = None
    with pyaudio.PyAudio() as p:
        try:
            default_dev = p.get_default_wasapi_loopback()
            default_index = default_dev["index"]
        except Exception:
            default_index = None

        for dev in p.get_loopback_device_info_generator():
            devices.append({
                "index": dev["index"],
                "name": dev["name"].replace(" [Loopback]", ""),
                "rate": int(dev["defaultSampleRate"]),
                "channels": max(1, int(dev["maxInputChannels"])),
            })
    return devices, default_index


def print_loopback_devices():
    devices, default_idx = get_loopback_devices()
    print("\nAvailable Windows System-Audio (WASAPI Loopback) Devices:")
    print("-" * 74)
    for d in devices:
        marker = " (Default)" if d["index"] == default_idx else ""
        print(f"  ID {d['index']:>2} | {d['name']} ({d['rate']} Hz, {d['channels']} ch){marker}")
    print("-" * 74)


class RollingAudioBuffer:
    """Thread-safe, sample-indexed rolling mono audio buffer held strictly in RAM."""

    def __init__(self, native_rate: int, max_seconds: float = 20.0):
        self.native_rate = native_rate
        self.max_samples = int(native_rate * max_seconds)
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._start_idx = 0
        self._end_idx = 0
        self._last_speech_idx = 0
        self._last_packet_time = time.monotonic()
        self._latest_rms = 0.0

    def append(self, samples: np.ndarray, rms: float, is_speech: bool):
        with self._lock:
            self._chunks.append(samples)
            self._end_idx += len(samples)
            self._latest_rms = rms
            self._last_packet_time = time.monotonic()
            if is_speech:
                self._last_speech_idx = self._end_idx

            while self._chunks and (self._end_idx - self._start_idx) > self.max_samples:
                dropped = self._chunks.popleft()
                self._start_idx += len(dropped)

    def clear(self):
        with self._lock:
            self._chunks.clear()
            self._start_idx = self._end_idx
            self._last_speech_idx = self._end_idx
            self._latest_rms = 0.0

    def discard_before(self, sample_idx: int):
        with self._lock:
            while self._chunks and (self._start_idx + len(self._chunks[0])) <= sample_idx:
                dropped = self._chunks.popleft()
                self._start_idx += len(dropped)

    def stats(self) -> tuple[int, int, int, float, float]:
        with self._lock:
            return (
                self._start_idx,
                self._end_idx,
                self._last_speech_idx,
                self._last_packet_time,
                self._latest_rms,
            )

    def get_slice(self, from_idx: int) -> tuple[np.ndarray, int, int]:
        with self._lock:
            if not self._chunks or from_idx >= self._end_idx:
                return np.empty(0, dtype=np.float32), self._end_idx, self._end_idx

            actual_from = max(from_idx, self._start_idx)
            full = np.concatenate(list(self._chunks))
            offset = actual_from - self._start_idx
            return full[offset:].copy(), actual_from, self._end_idx


class ModelLoaderThread(QThread):
    """Loads CTranslate2 model with automatic CUDA-to-CPU fallback and startup warmup."""

    loaded = pyqtSignal(object, str)  # (model, active_backend_label)
    failed = pyqtSignal(str)

    def __init__(self, model_dir: Path, requested_device: str, cpu_threads: int):
        super().__init__()
        self.model_dir = model_dir
        self.requested_device = requested_device
        self.cpu_threads = cpu_threads

    def _load_and_verify(self, device: str, compute_type: str) -> WhisperModel:
        kwargs = {
            "device": device,
            "compute_type": compute_type,
            "local_files_only": True,
        }
        if device == "cpu":
            kwargs["cpu_threads"] = self.cpu_threads

        model = WhisperModel(str(self.model_dir), **kwargs)
        # Warmup pass verifies CUDA DLLs (e.g., cublas64_12.dll) and pre-warms CPU threads
        dummy = np.zeros(WHISPER_SAMPLE_RATE // 2, dtype=np.float32)
        segs, _ = model.transcribe(
            dummy,
            language="en",
            task="transcribe",
            beam_size=1,
            without_timestamps=True,
            vad_filter=False,
        )
        _ = list(segs)
        return model

    def run(self):
        try:
            try_cuda = (
                self.requested_device == "cuda"
                or (self.requested_device == "auto" and ctranslate2.get_cuda_device_count() > 0)
            )
            if try_cuda:
                try:
                    model = self._load_and_verify("cuda", "float16")
                    self.loaded.emit(model, "CUDA fp16")
                    return
                except Exception:
                    if self.requested_device == "cuda":
                        raise

            model = self._load_and_verify("cpu", "int8")
            self.loaded.emit(model, f"CPU int8 ({self.cpu_threads}T)")
        except Exception as exc:
            self.failed.emit(f"Model load failed: {exc}")


class StreamingAudioWorker(QThread):
    """Continuously captures WASAPI loopback audio and streams fast rolling captions."""

    captions_updated = pyqtSignal(str, str, float)  # (committed_text, live_draft, latency_ms)
    status_changed = pyqtSignal(str, str)           # (label_text, dot_color_hex)
    level_changed = pyqtSignal(int)                 # 0-100 live audio meter
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        model: WhisperModel,
        model_lock: threading.Lock,
        device_index: int,
        rms_threshold: float,
    ):
        super().__init__()
        self.model = model
        self.model_lock = model_lock
        self.device_index = device_index
        self.rms_threshold = rms_threshold
        self._running = True
        self._paused = False
        self._clear_requested = False
        self._buffer: RollingAudioBuffer | None = None
        self._channels = 2

    def set_paused(self, paused: bool):
        self._paused = paused
        if paused:
            self.level_changed.emit(0)
            self.status_changed.emit("Paused", "#9CA3AF")
        else:
            self.status_changed.emit("Listening...", "#22C55E")

    def request_clear(self):
        self._clear_requested = True

    def stop(self):
        self._running = False

    def _audio_callback(self, in_data, frame_count, time_info, status):
        if not self._running:
            return (None, pyaudio.paComplete)
        if self._paused or self._buffer is None:
            return (None, pyaudio.paContinue)

        samples = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
        if self._channels > 1:
            reshaped = samples.reshape(-1, self._channels)
            ch_rms = np.sqrt(np.mean(reshaped * reshaped, axis=0))
            active_channels = int(np.sum(ch_rms > 1e-4))
            samples = np.clip(reshaped.sum(axis=1) / max(1, active_channels), -1.0, 1.0)

        rms = float(np.sqrt(np.mean(samples * samples)))
        self._buffer.append(samples, rms, is_speech=(rms >= self.rms_threshold))
        return (None, pyaudio.paContinue)

    def _transcribe_fast(self, audio_16k: np.ndarray) -> tuple[str, float]:
        """Single fast greedy pass: no Silero VAD overhead and no word_timestamps spike."""
        t0 = time.perf_counter()
        with self.model_lock:
            segments, _ = self.model.transcribe(
                audio_16k,
                language="en",
                task="transcribe",
                beam_size=1,
                temperature=0.0,
                without_timestamps=True,
                vad_filter=False,
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, (time.perf_counter() - t0) * 1000.0

    def run(self):
        p = pyaudio.PyAudio()
        stream = None

        try:
            target_device = p.get_device_info_by_index(self.device_index)
            if not target_device.get("isLoopbackDevice", False):
                target_device = p.get_wasapi_loopback_analogue_by_index(self.device_index)

            native_rate = int(target_device["defaultSampleRate"])
            self._channels = max(1, int(target_device["maxInputChannels"]))
            frames_per_buffer = int(native_rate * BLOCK_MS / 1000)

            self._buffer = RollingAudioBuffer(native_rate)

            stream = p.open(
                format=pyaudio.paInt16,
                channels=self._channels,
                rate=native_rate,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=target_device["index"],
                stream_callback=self._audio_callback,
            )
            stream.start_stream()
            self.status_changed.emit("Listening...", "#22C55E")

            pre_roll_samples = int(PRE_ROLL_S * native_rate)
            window_start = 0
            last_transcribed_end = 0
            committed_text = ""
            current_draft = ""
            last_latency_ms = 0.0
            active_status = "listening"

            while self._running:
                if self._clear_requested:
                    self._clear_requested = False
                    committed_text = ""
                    current_draft = ""
                    self._buffer.clear()
                    _, end_idx, _, _, _ = self._buffer.stats()
                    window_start = end_idx
                    last_transcribed_end = end_idx
                    self.captions_updated.emit("", "", last_latency_ms)

                if self._paused:
                    self._buffer.clear()
                    _, end_idx, _, _, _ = self._buffer.stats()
                    window_start = end_idx
                    last_transcribed_end = end_idx
                    current_draft = ""
                    time.sleep(0.05)
                    continue

                start_idx, end_idx, last_speech_idx, last_pkt_time, latest_rms = self._buffer.stats()
                pkt_gap_s = time.monotonic() - last_pkt_time
                meter_val = 0 if pkt_gap_s > 0.25 else min(100, int((latest_rms / 0.12) * 100))
                self.level_changed.emit(meter_val)

                if window_start < start_idx:
                    window_start = start_idx

                if last_speech_idx <= window_start:
                    window_start = max(window_start, end_idx - pre_roll_samples)
                    last_transcribed_end = window_start
                    self._buffer.discard_before(window_start)
                    if active_status != "listening":
                        active_status = "listening"
                        self.status_changed.emit("Listening...", "#22C55E")
                    time.sleep(0.04)
                    continue

                window_s = (end_idx - window_start) / native_rate
                new_audio_s = (end_idx - last_transcribed_end) / native_rate
                silence_tail_s = ((end_idx - last_speech_idx) / native_rate) + (
                    pkt_gap_s if pkt_gap_s > 0.25 else 0.0
                )

                # 1. Pause detected -> finalize and commit the active draft
                if silence_tail_s >= SILENCE_COMMIT_S:
                    if end_idx > last_transcribed_end and window_s >= 0.35:
                        audio_slice, _, slice_end = self._buffer.get_slice(window_start)
                        if len(audio_slice) > 0:
                            audio_16k = resample_to_16k(audio_slice, native_rate)
                            final_text, last_latency_ms = self._transcribe_fast(audio_16k)
                            if final_text:
                                current_draft = strip_overlap(committed_text, final_text)
                            last_transcribed_end = slice_end

                    if current_draft:
                        committed_text = append_rolling_text(committed_text, current_draft)
                        current_draft = ""
                        self.captions_updated.emit(committed_text, "", last_latency_ms)

                    window_start = end_idx
                    last_transcribed_end = end_idx
                    self._buffer.discard_before(window_start)
                    if active_status != "listening":
                        active_status = "listening"
                        self.status_changed.emit("Listening...", "#22C55E")
                    time.sleep(0.04)
                    continue

                # 2. Active speech -> fast rolling updates + overlap-deduplicated slides
                if window_s >= MIN_WINDOW_S and new_audio_s >= MIN_NEW_AUDIO_S:
                    if active_status != "live":
                        active_status = "live"
                        self.status_changed.emit("Live...", "#38BDF8")

                    audio_slice, actual_from, slice_end = self._buffer.get_slice(window_start)
                    slice_s = len(audio_slice) / native_rate
                    if slice_s < 0.25:
                        time.sleep(0.04)
                        continue

                    audio_16k = resample_to_16k(audio_slice, native_rate)
                    raw_text, last_latency_ms = self._transcribe_fast(audio_16k)
                    last_transcribed_end = slice_end
                    deduped = strip_overlap(committed_text, raw_text) if raw_text else ""

                    if slice_s >= SLIDE_THRESHOLD_S:
                        # Commit stable words, keep the final word in draft to protect cut boundaries
                        words = deduped.split()
                        if len(words) > 2:
                            committed_text = append_rolling_text(
                                committed_text, " ".join(words[:-1])
                            )
                            current_draft = words[-1]
                        elif words:
                            committed_text = append_rolling_text(committed_text, deduped)
                            current_draft = ""

                        advance_s = max(0.5, slice_s - KEEP_TAIL_S)
                        window_start = actual_from + int(advance_s * native_rate)
                        self._buffer.discard_before(window_start)
                        if self._running:
                            self.captions_updated.emit(committed_text, current_draft, last_latency_ms)
                    else:
                        if deduped and self._running:
                            current_draft = deduped
                            self.captions_updated.emit(committed_text, current_draft, last_latency_ms)
                else:
                    time.sleep(0.04)

        except Exception as exc:
            if self._running:
                self.error_occurred.emit(f"Audio device error: {exc}")
        finally:
            def _cleanup(s, pa):
                try:
                    if s is not None:
                        s.stop_stream()
                        s.close()
                except Exception:
                    pass
                try:
                    pa.terminate()
                except Exception:
                    pass

            threading.Thread(target=_cleanup, args=(stream, p), daemon=True).start()


class CaptionOverlay(QWidget):
    """Frameless, always-on-top caption overlay with position, size, and colour controls."""

    def __init__(
        self,
        model_dir: Path,
        initial_device_index: int | None,
        rms_threshold: float,
        requested_device: str,
        cpu_threads: int,
    ):
        super().__init__()
        self._drag_offset = None
        self._paused = False
        self._rms_threshold = rms_threshold
        self._model: WhisperModel | None = None
        self._backend_label = "CPU int8"
        self._model_lock = threading.Lock()
        self._worker: StreamingAudioWorker | None = None
        self._retired_workers: list[StreamingAudioWorker] = []

        self._font_size = 15
        self._theme_idx = 0
        self._last_committed = ""
        self._last_draft = ""

        self._devices, default_idx = get_loopback_devices()
        self._selected_device_index = (
            initial_device_index if initial_device_index is not None else default_idx
        )

        self._init_ui()

        self._loader = ModelLoaderThread(model_dir, requested_device, cpu_threads)
        self._loader.loaded.connect(self._on_model_loaded)
        self._loader.failed.connect(self._on_error)
        self._loader.start()

    def _init_ui(self):
        self.setWindowTitle("Celtic Accent Live Captions")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedWidth(960)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setObjectName("overlayCard")
        card.setStyleSheet(
            """
            QFrame#overlayCard {
                background-color: rgba(15, 23, 42, 232);
                border: 1px solid rgba(148, 163, 184, 95);
                border-radius: 14px;
            }
            QComboBox {
                background-color: rgba(30, 41, 59, 220);
                color: #E2E8F0;
                border: 1px solid rgba(148, 163, 184, 80);
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 11px;
                min-width: 210px;
                max-width: 260px;
            }
            QComboBox QAbstractItemView {
                background-color: #1E293B;
                color: #F8FAFC;
                selection-background-color: #334155;
                border: 1px solid #475569;
            }
            QProgressBar {
                background-color: rgba(51, 65, 85, 160);
                border: none;
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background-color: #22C55E;
                border-radius: 3px;
            }
            QPushButton {
                background-color: rgba(51, 65, 85, 180);
                color: #E2E8F0;
                border: none;
                border-radius: 6px;
                padding: 3px 8px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(71, 85, 105, 230);
            }
            QPushButton#closeBtn:hover {
                background-color: rgba(220, 38, 38, 220);
            }
            """
        )

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 10, 18, 14)
        card_layout.setSpacing(8)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)

        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet("color: #F59E0B; font-size: 12px;")

        self.status_label = QLabel("Loading...")
        self.status_label.setFixedWidth(74)
        self.status_label.setStyleSheet("color: #CBD5E1; font-size: 11px; font-weight: 600;")

        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.level_bar.setValue(0)
        self.level_bar.setTextVisible(False)
        self.level_bar.setFixedSize(56, 7)

        self.device_combo = QComboBox()
        self.device_combo.view().setMinimumWidth(440)
        selected_combo_pos = 0
        for pos, dev in enumerate(self._devices):
            label = f"{dev['name']} ({dev['channels']}ch)"
            self.device_combo.addItem(label, dev["index"])
            if dev["index"] == self._selected_device_index:
                selected_combo_pos = pos
        if self._devices:
            self.device_combo.setCurrentIndex(selected_combo_pos)
            self._selected_device_index = self.device_combo.currentData()
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)

        self.metrics_label = QLabel("Initializing...")
        self.metrics_label.setStyleSheet("color: #94A3B8; font-size: 11px;")

        # Size & Colour controls (PDD Primary Objective 5)
        smaller_btn = QPushButton("A-")
        smaller_btn.setToolTip("Decrease caption font size")
        smaller_btn.setFixedWidth(28)
        smaller_btn.clicked.connect(lambda: self._adjust_font_size(-2))

        larger_btn = QPushButton("A+")
        larger_btn.setToolTip("Increase caption font size")
        larger_btn.setFixedWidth(28)
        larger_btn.clicked.connect(lambda: self._adjust_font_size(2))

        self.color_btn = QPushButton("White")
        self.color_btn.setToolTip("Cycle caption colour theme")
        self.color_btn.clicked.connect(self._cycle_color_theme)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(self._toggle_pause)

        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self._clear_captions)

        close_btn = QPushButton("✕")
        close_btn.setObjectName("closeBtn")
        close_btn.setFixedWidth(26)
        close_btn.clicked.connect(self.close)

        top_bar.addWidget(self.status_dot)
        top_bar.addWidget(self.status_label)
        top_bar.addWidget(self.level_bar)
        top_bar.addWidget(self.device_combo)
        top_bar.addWidget(self.metrics_label)
        top_bar.addStretch()
        top_bar.addWidget(smaller_btn)
        top_bar.addWidget(larger_btn)
        top_bar.addWidget(self.color_btn)
        top_bar.addWidget(self.pause_btn)
        top_bar.addWidget(clear_btn)
        top_bar.addWidget(close_btn)
        card_layout.addLayout(top_bar)

        self.caption_label = QLabel("Loading offline Whisper model...")
        self.caption_label.setTextFormat(Qt.TextFormat.RichText)
        self.caption_label.setWordWrap(True)
        self.caption_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom
        )
        self.caption_label.setFixedHeight(96)
        self.caption_label.setFont(QFont("Segoe UI", self._font_size, QFont.Weight.DemiBold))
        card_layout.addWidget(self.caption_label)

        outer_layout.addWidget(card)
        self.adjustSize()
        self._position_bottom_center()

    def _position_bottom_center(self):
        screen = QApplication.primaryScreen().availableGeometry()
        x = screen.x() + (screen.width() - self.width()) // 2
        y = screen.y() + screen.height() - self.height() - 48
        self.move(x, y)

    def _adjust_font_size(self, delta: int):
        self._font_size = max(11, min(24, self._font_size + delta))
        self.caption_label.setFont(QFont("Segoe UI", self._font_size, QFont.Weight.DemiBold))
        self.caption_label.setFixedHeight(int(self._font_size * 6.4))
        self.adjustSize()

    def _cycle_color_theme(self):
        self._theme_idx = (self._theme_idx + 1) % len(COLOR_THEMES)
        name, _, _ = COLOR_THEMES[self._theme_idx]
        self.color_btn.setText(name)
        if self._last_committed or self._last_draft:
            self._render_captions()

    def _render_captions(self):
        _, committed_hex, draft_hex = COLOR_THEMES[self._theme_idx]
        committed = self._last_committed
        draft = self._last_draft

        if committed and draft and (len(committed) + len(draft) + 1) > MAX_DISPLAY_CHARS:
            keep_committed = max(0, MAX_DISPLAY_CHARS - len(draft) - 1)
            if keep_committed > 0:
                c_slice = committed[-keep_committed:]
                sp = c_slice.find(" ")
                committed = c_slice[sp + 1 :] if sp != -1 else c_slice
            else:
                committed = ""

        parts = []
        if committed:
            parts.append(f'<span style="color:{committed_hex};">{html.escape(committed)}</span>')
        if draft:
            parts.append(f'<span style="color:{draft_hex};">{html.escape(draft)}</span>')
        self.caption_label.setText(" ".join(parts))

    def _on_model_loaded(self, model: WhisperModel, backend_label: str):
        self._model = model
        self._backend_label = backend_label
        self.metrics_label.setText(backend_label)
        self.caption_label.setText(
            '<span style="color:#94A3B8;">Play audio — words will stream live as speech is detected.</span>'
        )
        if self._selected_device_index is not None:
            self._start_worker(self._selected_device_index)
        else:
            self._on_error("No Windows WASAPI loopback audio devices found.")

    def _stop_current_worker(self):
        if self._worker is not None:
            old = self._worker
            self._worker = None
            try:
                old.captions_updated.disconnect()
                old.status_changed.disconnect()
                old.level_changed.disconnect()
                old.error_occurred.disconnect()
            except Exception:
                pass
            old.stop()
            self._retired_workers.append(old)
            old.finished.connect(
                lambda w=old: self._retired_workers.remove(w)
                if w in self._retired_workers
                else None
            )

    def _start_worker(self, device_index: int):
        if self._model is None:
            return
        self._stop_current_worker()
        self.level_bar.setValue(0)
        worker = StreamingAudioWorker(
            self._model, self._model_lock, device_index, self._rms_threshold
        )
        worker.captions_updated.connect(self._on_captions_updated)
        worker.status_changed.connect(self._on_status)
        worker.level_changed.connect(self.level_bar.setValue)
        worker.error_occurred.connect(self._on_error)
        if self._paused:
            worker.set_paused(True)
        self._worker = worker
        worker.start()

    def _on_device_changed(self, combo_idx: int):
        device_index = self.device_combo.itemData(combo_idx)
        if device_index is not None:
            self._selected_device_index = device_index
            self._start_worker(device_index)

    def _toggle_pause(self):
        self._paused = not self._paused
        self.pause_btn.setText("Resume" if self._paused else "Pause")
        if self._worker is not None:
            self._worker.set_paused(self._paused)

    def _clear_captions(self):
        self._last_committed = ""
        self._last_draft = ""
        self.caption_label.setText("")
        if self._worker is not None:
            self._worker.request_clear()

    def _on_status(self, text: str, color: str):
        self.status_label.setText(text)
        self.status_dot.setStyleSheet(f"color: {color}; font-size: 12px;")

    def _on_captions_updated(self, committed: str, draft: str, latency_ms: float):
        self._last_committed = committed
        self._last_draft = draft
        self._render_captions()
        if latency_ms > 0:
            self.metrics_label.setText(f"{self._backend_label} | {latency_ms:.0f} ms")

    def _on_error(self, message: str):
        self._on_status("Error", "#EF4444")
        self.caption_label.setText(
            f'<span style="color:#FCA5A5;">{html.escape(message)}</span>'
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if event.buttons() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event):
        self._drag_offset = None

    def closeEvent(self, event):
        self._stop_current_worker()
        event.accept()
        QApplication.quit()


def main():
    parser = argparse.ArgumentParser(
        description="Real-time streaming Celtic-accent caption overlay (Windows WASAPI loopback)."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=resolve_default_model_dir(),
        help="Path to exported CTranslate2 model directory.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Initial output/loopback device ID (run --list-devices to view).",
    )
    parser.add_argument(
        "--compute",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference backend: auto tries NVIDIA CUDA then falls back to CPU int8.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.005,
        help="RMS volume threshold for audio capture.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_CPU_THREADS,
        help="Number of CPU threads for CTranslate2 inference.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available Windows WASAPI loopback devices and exit.",
    )
    args = parser.parse_args()

    if args.list_devices:
        print_loopback_devices()
        return

    if not args.model_dir.exists():
        print(f"Error: Model directory '{args.model_dir}' not found. Run src/export_ct2.py first.")
        sys.exit(1)

    app = QApplication(sys.argv)
    overlay = CaptionOverlay(
        args.model_dir, args.device, args.threshold, args.compute, args.threads
    )
    overlay.show()
    exit_code = app.exec()
    os._exit(exit_code)


if __name__ == "__main__":
    main()

