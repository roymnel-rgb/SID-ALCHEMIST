"""SID Alchemist main window."""
from __future__ import annotations

import sys
import threading
from dataclasses import asdict, fields
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QPalette
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider,
                               QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..cleanup import GRIDS
from .. import __version__
from ..arrange import MODE_LABELS, MODES, PANS
from ..audio import AUDIO_EXT
from ..hardware import detect
from ..instruments import LIBRARY, PRESETS, WAVEFORMS, library_with
from ..jobs import Job, Queue
from ..pipeline import Cancelled, Options, Project, Reporter, analyse, export, remix, render
from ..sources import Context, NeedsAuthorization, fetch
from ..sources.spotify import AmbiguousMatch
from .meters import LEDMeter, VUMeter
from .player import Player
from .timeline import Timeline

FILES = "Music and MIDI (" + " ".join(f"*{e}" for e in sorted(AUDIO_EXT)) + " *.mid *.midi);;All files (*)"


class Task(QThread):
    progress = Signal(float, str)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(object)

    def __init__(self, fn):
        super().__init__()
        self.fn, self.cancel_event = fn, threading.Event()

    def run(self):
        rep = Reporter(self.progress.emit, self.cancel_event.is_set, self.log.emit)
        try:
            self.done.emit(self.fn(rep))
        except BaseException as exc:        # delivered to the UI thread
            self.failed.emit(exc)


class QueueWorker(QObject):
    """Runs the persistent queue on a background thread."""

    def __init__(self, queue: Queue):
        super().__init__()
        self.queue, self.stop = queue, threading.Event()
        self.thread = None

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop.clear()
        self.thread = threading.Thread(target=self.queue.run, kwargs={"stop": self.stop}, daemon=True)
        self.thread.start()

    def shutdown(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=15)

    @property
    def busy(self) -> bool:
        return bool(self.thread and self.thread.is_alive())


def combo(items, tip=""):
    box = QComboBox()
    for label, value in items:
        box.addItem(label, value)
    box.setToolTip(tip)
    return box


def button(text, slot, tip=""):
    b = QPushButton(text)
    b.clicked.connect(slot)
    b.setToolTip(tip)
    return b


class MainWindow(QMainWindow):
    def __init__(self, queue: Queue | None = None):
        super().__init__()
        self.setWindowTitle("SID Alchemist")
        self.resize(1220, 820)
        self.setAcceptDrops(True)
        self.settings = QSettings("SIDAlchemist", "SIDAlchemist")
        self.project: Project | None = None
        self.task: Task | None = None
        self.overrides: dict = {}
        self.assignments: dict = {}
        self.muted: set = set()
        self.queue = queue or Queue()
        self.worker = QueueWorker(self.queue)
        self.player = Player()
        self.hardware = detect()
        self._build()
        self.player.tick.connect(self._on_tick)
        self.player.state_changed.connect(lambda p: self.play_button.setText("Pause" if p else "Play"))
        self.queue_timer = QTimer(self)
        self.queue_timer.timeout.connect(self._refresh_queue)
        self.queue_timer.start(500)
        self._busy(False)
        self.log(self.hardware.summary())
        self.log("Processing device: " + self.hardware.device()[2])

    # ---------------------------------------------------------------- layout
    def _build(self):
        root = QWidget()
        layout = QVBoxLayout(root)

        row = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText("Paste a YouTube, SoundCloud, Bandcamp, Internet Archive or Spotify track "
                                      "link, or a file path — then press Enter")
        self.input.returnPressed.connect(self.import_text)
        row.addWidget(self.input, 1)
        row.addWidget(button("Import", self.import_text))
        row.addWidget(button("Open file…", self.open_file))
        row.addWidget(button("Add folder to queue…", self.add_folder))
        layout.addLayout(row)
        row = QHBoxLayout()
        self.authorized = QCheckBox("I own, or am permitted to download and use, what I link to")
        row.addWidget(self.authorized)
        row.addStretch()
        self.library_label = QLabel()
        row.addWidget(self.library_label)
        row.addWidget(button("Music library…", self.choose_library, "Used to match Spotify links"))
        layout.addLayout(row)
        self._show_library()

        row = QHBoxLayout()
        self.mode = combo([(v, k) for k, v in MODE_LABELS.items()])
        self.mode.setCurrentIndex(1)
        self.preset = combo([("Auto (suggested)", None)] + [(n, n) for n in PRESETS])
        self.model = combo([("Chip: preset", None), ("MOS 6581", 6581), ("MOS 8580", 8580)])
        self.drums = combo([("SID drums", "sid"), ("Original drums (hybrid)", "original"), ("No drums", "none")])
        self.vocals = combo([("Vocal → SID lead", "lead"), ("Remove vocal melody", "remove")])
        self.separation = combo([("Separation: auto", "auto"), ("AI (Demucs)", "demucs"), ("Basic split", "hpss")])
        self.replace = QCheckBox("Replace vocals only")
        self.replace.setToolTip("Keep the original backing and swap the singer for a SID voice (needs AI stems)")
        self.dynamics = QCheckBox("Follow song sections")
        self.dynamics.setChecked(True)
        self.dynamics.setToolTip("Thinner intro, verses and breaks; full choruses with a snare fill leading in")
        for w in (self.mode, self.preset, self.model, self.drums, self.vocals, self.separation, self.replace,
                  self.dynamics):
            row.addWidget(w)
        row.addStretch()
        layout.addLayout(row)

        row = QHBoxLayout()
        self.smooth = QCheckBox("Smooth pitch bends")
        self.smooth.setToolTip("Flatten slides and scoops in the notes, and switch off instrument vibrato and glide")
        self.quantize = combo([("Quantize: off" if g == "off" else f"Quantize: {g}", g) for g in GRIDS])
        self.bpm = QDoubleSpinBox()
        self.bpm.setRange(0, 250)
        self.bpm.setDecimals(1)
        self.bpm.setSpecialValueText("Grid tempo: auto")
        self.bpm.setSuffix(" BPM")
        self.bpm.setToolTip("Set this only if quantizing sounds wrong because the detected tempo is off")
        self.engine = combo([("Engines: best available", "auto"), ("Require the best engines", "best"),
                             ("Cloud (uploads the song)", "cloud"),
                             ("Built-in only (fast)", "basic")])
        self.engine.setToolTip("SheetSage2, MuScriptor and Mel-Band RoFormer; used at the next import.\n"
                               "Cloud uploads the song to your private Hugging Face Space.")
        for w in (self.engine, self.smooth, self.quantize, self.bpm):
            row.addWidget(w)
        row.addStretch()
        layout.addLayout(row)

        row = QHBoxLayout()
        self.rerender_button = button("Re-render with changes", self.rerender)
        self.cancel_button = button("Cancel", self.cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFormat("")
        row.addWidget(self.rerender_button)
        row.addWidget(self.progress, 1)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._arrangement_tab(), "Arrangement")
        self.tabs.addTab(self._instrument_tab(), "SID instruments")
        self.tabs.addTab(self._mixer_tab(), "Mixer")
        self.report_view = QPlainTextEdit(readOnly=True)
        self.tabs.addTab(self.report_view, "Analysis && quality")
        self.tabs.addTab(self._queue_tab(), "Batch queue")
        self.log_view = QPlainTextEdit(readOnly=True)
        self.tabs.addTab(self.log_view, "Log")
        layout.addWidget(self.tabs, 1)

        row = QHBoxLayout()
        self.play_button = button("Play", self.toggle_play)
        row.addWidget(self.play_button)
        row.addWidget(button("Stop", self.player.stop))
        self.ab = combo([("Listening: SID remix", "remix"), ("Listening: Original", "original")],
                        "A/B comparison (keeps the play position). Shortcut: Tab-free 'B'")
        self.ab.currentIndexChanged.connect(self._switch_ab)
        row.addWidget(self.ab)
        column = QVBoxLayout()
        self.seek = QSlider(Qt.Horizontal)
        self.seek.sliderReleased.connect(lambda: self.player.seek(self.seek.value() / 1000))
        self.time_label = QLabel("0:00 / 0:00")
        self.led = LEDMeter()
        column.addWidget(self.seek)
        column.addWidget(self.led)
        column.addWidget(self.time_label)
        row.addLayout(column, 1)
        self.vu_left, self.vu_right = VUMeter("L"), VUMeter("R")
        row.addWidget(self.vu_left)
        row.addWidget(self.vu_right)
        layout.addLayout(row)
        self.setCentralWidget(root)

        menu = self.menuBar().addMenu("&File")
        for text, slot, key in (("Open file…", self.open_file, "Ctrl+O"),
                                ("Open project…", self.open_project, "Ctrl+Shift+O"),
                                ("Save project…", self.save_project, "Ctrl+S"),
                                ("Export…", self.export_dialog, "Ctrl+E"), ("Quit", self.close, "Ctrl+Q")):
            action = QAction(text, self, shortcut=key)
            action.triggered.connect(slot)
            menu.addAction(action)
        ab_action = QAction("Toggle original / remix", self, shortcut="Ctrl+B")
        ab_action.triggered.connect(lambda: self.ab.setCurrentIndex(1 - self.ab.currentIndex()))
        play_action = QAction("Play / pause", self, shortcut="Ctrl+Space")
        play_action.triggered.connect(self.toggle_play)
        view = self.menuBar().addMenu("&Playback")
        view.addActions([play_action, ab_action])
        help_menu = self.menuBar().addMenu("&Help")
        about = help_menu.addAction("About")
        about.triggered.connect(lambda: QMessageBox.about(
            self, "SID Alchemist", f"SID Alchemist {__version__}\nGPL-3.0-or-later\n"
            "SID emulation: libresidfp (GPL-2+). Transcription: Basic Pitch. Separation: Demucs."))
        self.export_button = button("Export MP3 / WAV / FLAC / MIDI…", self.export_dialog)
        self.statusBar().addPermanentWidget(self.export_button)

    def _arrangement_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.player.seek)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.timeline)
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll)
        row = QHBoxLayout()
        row.addWidget(QLabel("Zoom"))
        zoom = QSlider(Qt.Horizontal)
        zoom.setRange(10, 200)
        zoom.setValue(40)
        zoom.valueChanged.connect(self.timeline.set_zoom)
        row.addWidget(zoom)
        row.addWidget(QLabel("Hatched notes = low transcription confidence"))
        layout.addLayout(row)
        return page

    def _instrument_tab(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        self.voice_table = QTableWidget(0, 4)
        self.voice_table.setHorizontalHeaderLabels(["Voice", "Role", "Instrument", "Play"])
        self.voice_table.verticalHeader().hide()
        self.voice_table.setColumnWidth(2, 180)
        layout.addWidget(self.voice_table, 3)
        box = QGroupBox("Edit instrument (applies to every voice using it)")
        form = QFormLayout(box)
        self.edit_name = combo([(n, n) for n in LIBRARY])
        self.edit_name.currentIndexChanged.connect(self._load_instrument)
        form.addRow("Instrument", self.edit_name)
        self.params = {}
        def add(key, label, widget):
            self.params[key] = widget
            form.addRow(label, widget)
            signal = (widget.currentIndexChanged if isinstance(widget, QComboBox) else
                      widget.toggled if isinstance(widget, QCheckBox) else widget.valueChanged)
            signal.connect(lambda *_: self._edit_instrument(key))
        add("waveform", "Waveform", combo([(w, w) for w in WAVEFORMS]))
        for key, label, hi in (("attack", "Attack", 15), ("decay", "Decay", 15), ("sustain", "Sustain", 15),
                               ("release", "Release", 15), ("pulse_width", "Pulse width", 4095),
                               ("pwm_depth", "PWM depth", 2000), ("cutoff", "Filter cutoff", 2047),
                               ("cutoff_env", "Cutoff envelope", 2047), ("resonance", "Resonance", 15)):
            w = QSpinBox()
            w.setRange(0, hi)
            add(key, label, w)
        for key, label, hi, step in (("pwm_hz", "PWM rate (Hz)", 20, 0.1), ("vibrato_cents", "Vibrato (cents)", 100, 1),
                                     ("vibrato_hz", "Vibrato rate (Hz)", 12, 0.1), ("portamento", "Portamento (s)", 1, 0.01)):
            w = QDoubleSpinBox()
            w.setRange(0, hi)
            w.setSingleStep(step)
            add(key, label, w)
        add("ring", "Ring modulation", QCheckBox("uses the previous voice"))
        add("sync", "Oscillator sync", QCheckBox("uses the previous voice"))
        add("filtered", "Through the filter", QCheckBox())
        add("filter_mode", "Filter type", combo([(m, m) for m in ("lowpass", "bandpass", "highpass")]))
        side = QScrollArea()
        side.setWidget(box)
        side.setWidgetResizable(True)
        layout.addWidget(side, 2)
        self._load_instrument()
        return page

    def _mixer_tab(self):
        page = QScrollArea()
        inner = QWidget()
        self.mixer_grid = QGridLayout(inner)
        page.setWidget(inner)
        page.setWidgetResizable(True)
        self.mix_sliders: dict = {}
        self.mix_timer = QTimer(self, singleShot=True, interval=350)
        self.mix_timer.timeout.connect(self._apply_mix)
        self._rebuild_mixer(2)
        # Each SID mode has its own chip count and default panning.
        self.mode.currentIndexChanged.connect(lambda: self._rebuild_mixer(MODES[self.mode.currentData()]))
        return page

    def _rebuild_mixer(self, chips: int):
        while item := self.mixer_grid.takeAt(0):
            item.widget().deleteLater()
        old = {k: s.value() for k, s in self.mix_sliders.items()}
        self.mix_sliders = {}
        rows = [("master", "Master (dB)", -18, 6, 0), ("loudness", "Loudness target (LUFS)", -24, -9, -14),
                ("width", "Stereo width (%)", 0, 160, 100), ("reverb", "Reverb (%)", 0, 40, 0),
                ("drums", "Original drums, hybrid (dB)", -18, 12, 0),
                ("backing", "Original backing, vocal replace (dB)", -18, 12, 0)]
        for i in range(chips):
            rows.append((f"gain{i}", f"SID {i + 1} level (dB)", -24, 12, 0))
            rows.append((f"pan{i}", f"SID {i + 1} pan (L−/R+)", -100, 100, int(PANS[chips][i] * 100)))
        for r, (key, label, lo, hi, default) in enumerate(rows):
            slider = QSlider(Qt.Horizontal)
            slider.setRange(lo, hi)
            slider.setValue(old.get(key, default) if not key.startswith("pan") else default)
            value = QLabel(str(slider.value()))
            value.setMinimumWidth(40)
            slider.valueChanged.connect(lambda v, lab=value: (lab.setText(str(v)), self.mix_timer.start()))
            for col, w in enumerate((QLabel(label), slider, value)):
                self.mixer_grid.addWidget(w, r, col)
            self.mix_sliders[key] = slider
        self.mixer_grid.setRowStretch(len(rows), 1)

    def _queue_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.queue_table = QTableWidget(0, 4)
        self.queue_table.setHorizontalHeaderLabels(["Source", "Status", "Progress", "Details"])
        self.queue_table.setColumnWidth(0, 420)
        self.queue_table.horizontalHeader().setStretchLastSection(True)
        self.queue_table.setSelectionBehavior(QTableWidget.SelectRows)
        layout.addWidget(self.queue_table)
        row = QHBoxLayout()
        row.addWidget(button("Start queue", self.worker.start))
        row.addWidget(button("Pause queue", lambda: self.worker.stop.set()))
        row.addWidget(button("Cancel selected", lambda: [self.queue.cancel(i) for i in self._selected_jobs()]))
        row.addWidget(button("Retry selected", lambda: [self.queue.retry(i) for i in self._selected_jobs()]))
        row.addWidget(button("Clear finished", self.queue.clear_finished))
        row.addStretch()
        layout.addLayout(row)
        return page

    # ---------------------------------------------------------------- state
    def log(self, msg: str):
        self.log_view.appendPlainText(msg)

    def options(self) -> Options:
        o = Options(mode=self.mode.currentData(), preset=self.preset.currentData(), model=self.model.currentData(),
                    separation=self.separation.currentData(), vocals=self.vocals.currentData(),
                    drums=self.drums.currentData(), replace_vocals_only=self.replace.isChecked(),
                    assignments=dict(self.assignments), overrides={k: dict(v) for k, v in self.overrides.items()},
                    muted=sorted(self.muted), dynamics=self.dynamics.isChecked(),
                    smooth=self.smooth.isChecked(), engine=self.engine.currentData(), quantize=self.quantize.currentData(),
                    bpm=self.bpm.value() or None)
        s = {k: w.value() for k, w in self.mix_sliders.items()}
        chips = sum(k.startswith("gain") for k in s)
        o.mix.master_db, o.mix.loudness = s["master"], s["loudness"]
        o.mix.width, o.mix.reverb = s["width"] / 100, s["reverb"] / 100
        o.mix.original_drums_db, o.mix.original_backing_db = s["drums"], s["backing"]
        o.mix.chip_gain_db = [s[f"gain{i}"] for i in range(chips)]
        o.mix.chip_pan = [s[f"pan{i}"] / 100 for i in range(chips)]
        return o

    def _apply_options(self, o: Options):
        for box, value in ((self.mode, o.mode), (self.preset, o.preset), (self.model, o.model),
                           (self.separation, o.separation), (self.vocals, o.vocals), (self.drums, o.drums)):
            box.setCurrentIndex(max(0, box.findData(value)))
        self.replace.setChecked(o.replace_vocals_only)
        self.dynamics.setChecked(o.dynamics)
        self.smooth.setChecked(o.smooth)
        self.engine.setCurrentIndex(max(0, self.engine.findData(o.engine)))
        self.quantize.setCurrentIndex(max(0, self.quantize.findData(o.quantize)))
        self.bpm.setValue(o.bpm or 0)
        self.assignments, self.overrides, self.muted = dict(o.assignments), dict(o.overrides), set(o.muted)
        chips = MODES[o.mode]
        self._rebuild_mixer(chips)
        m = o.mix
        values = {"master": m.master_db, "loudness": m.loudness, "width": m.width * 100, "reverb": m.reverb * 100,
                  "drums": m.original_drums_db, "backing": m.original_backing_db,
                  **{f"gain{i}": g for i, g in enumerate(m.chip_gain_db)},
                  **{f"pan{i}": p * 100 for i, p in enumerate(m.chip_pan)}}
        for key, v in values.items():
            if key in self.mix_sliders:
                self.mix_sliders[key].setValue(int(round(v)))
        self.mix_timer.stop()
        self._load_instrument()

    def _busy(self, busy: bool):
        ready = not busy and self.project is not None and self.project.remix is not None
        self.cancel_button.setEnabled(busy)
        self.rerender_button.setEnabled(not busy and self.project is not None)
        self.export_button.setEnabled(ready)
        self.play_button.setEnabled(ready)

    def _run(self, fn, done):
        if self.task and self.task.isRunning():
            QMessageBox.information(self, "Busy", "A conversion is already running. Cancel it first, "
                                                  "or add this to the batch queue.")
            return
        self.task = Task(fn)
        self.task.progress.connect(lambda f, s: (self.progress.setValue(int(f * 1000)),
                                                 self.progress.setFormat(f"{s}  %p%")))
        self.task.log.connect(self.log)
        self.task.done.connect(lambda result: (self._busy(False), done(result)))
        self.task.failed.connect(self._failed)
        self._busy(True)
        self.cancel_button.setEnabled(True)
        self.task.start()

    def _failed(self, exc):
        self._busy(False)
        self.progress.setValue(0)
        if isinstance(exc, Cancelled):
            self.progress.setFormat("Cancelled")
            return
        self.progress.setFormat("Failed")
        self.log(f"Error: {exc}")
        if isinstance(exc, AmbiguousMatch):
            labels = [f"{s:.0%}  {i.artist} – {i.title}  [{i.duration:.0f}s]  {i.path}" for s, i in exc.candidates]
            choice, ok = QInputDialog.getItem(self, "Which recording?", str(exc), labels, 0, False)
            if ok:
                path = exc.candidates[labels.index(choice)][1].path
                QTimer.singleShot(0, lambda: self.convert_source(path))
            return
        title = "Permission needed" if isinstance(exc, NeedsAuthorization) else "SID Alchemist"
        QMessageBox.warning(self, title, str(exc))

    # ---------------------------------------------------------------- actions
    def import_text(self):
        text = self.input.text().strip().strip("'\"")
        if not text:
            return
        if not text.startswith(("http", "spotify:")):
            path = Path(text).expanduser()
            if path.is_dir():
                return self.queue_sources([str(path)])
        self.convert_source(text)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open music", str(Path.home() / "Music"), FILES)
        if path:
            self.input.setText(path)
            self.convert_source(path)

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder to convert", str(Path.home() / "Music"))
        if folder:
            self.queue_sources([folder])

    def queue_sources(self, sources: list[str]):
        out = QFileDialog.getExistingDirectory(self, "Where should the MP3s go?", str(Path.home() / "Music"))
        if not out:
            return
        options = asdict(self.options())
        options["assignments"], options["muted"] = dict(self.assignments), []
        library = self._library()
        for source in sources:
            # A folder becomes one job per file, so each track has its own progress and retry.
            try:
                items = ([str(t.path) for t in fetch(source, Context())] if Path(source).is_dir() else [source])
            except Exception as exc:
                QMessageBox.warning(self, "SID Alchemist", str(exc))
                continue
            for item in items:
                self.queue.add(Job(item, out, options, authorized=self.authorized.isChecked(), library=library))
        self.tabs.setCurrentIndex(4)
        self.worker.start()

    def convert_source(self, source: str):
        self.player.stop()
        options, ctx_library = self.options(), self._library()
        authorized = self.authorized.isChecked()

        def work(rep):
            tracks = fetch(source, Context(authorized, ctx_library or None, rep))
            project = analyse(tracks[0].path, options, rep)
            project.score.title = tracks[0].title
            extra = [str(t.path) for t in tracks[1:]]
            return render(project, options, rep), extra

        def done(result):
            project, extra = result
            self._show(project)
            if extra:
                self.log(f"The link holds {len(extra) + 1} tracks; the first was converted.")
                if QMessageBox.question(self, "More tracks", f"Queue the other {len(extra)}?") == QMessageBox.Yes:
                    self.queue_sources(extra)

        self._run(work, done)

    def rerender(self):
        if not self.project:
            return
        self.player.pause()
        project, options = self.project, self.options()
        self._run(lambda rep: render(project, options, rep), self._show)

    def cancel(self):
        if self.task:
            self.task.cancel_event.set()
            self.progress.setFormat("Cancelling…")

    def _apply_mix(self):
        p = self.project
        if not p or not p.chips or (self.task and self.task.isRunning()):
            return
        if len(p.chips) != sum(k.startswith("gain") for k in self.mix_sliders):
            return
        remix(p, self.options())
        self.player.set_track("remix", p.remix)

    def _show(self, project: Project):
        self.project = project
        arr, s = project.arrangement, project.score
        self.player.set_track("remix", project.remix)
        self.player.set_track("original", project.original)
        self.seek.setRange(0, int(self.player.length() / 44.1))
        if len(project.chips) != sum(k.startswith("gain") for k in self.mix_sliders):
            self._rebuild_mixer(len(project.chips))
        self.timeline.set_data(arr, s)
        self._fill_voices()
        lines = [f"{s.title}", f"Tempo {s.tempo:.1f} BPM · key {s.key} (confidence {s.key_confidence:.0%}) · "
                 f"suggested style {s.genre} (confidence {s.genre_confidence:.0%}) · used {arr.preset.name}, "
                 f"MOS {arr.model}", ""]
        r = project.report
        lines += [f"Harmony match with original: {r.get('harmony_match', 'n/a')}",
                  f"Rhythm match with original: {r.get('rhythm_match', 'n/a')}",
                  f"Peak {r['peak_dbfs']} dBFS, RMS {r['rms_dbfs']} dBFS, clipped samples {r['clipped_samples']}", ""]
        for name, info in r["transcription"].items():
            lines.append(f"{name}: {info['notes']} notes, mean confidence {info['mean_confidence']:.0%}, "
                         f"{info['low_confidence']} doubtful")
        lines += [""] + [f"⚠ {w}" for w in r["issues"] + r["warnings"]]
        self.report_view.setPlainText("\n".join(lines))
        for w in r["issues"] + r["warnings"]:
            self.log("⚠ " + w)
        self.statusBar().showMessage(f"{s.title} — {s.tempo:.0f} BPM, {s.key}"
                                     + (f" — {len(r['warnings'])} warning(s), see Analysis" if r["warnings"] else ""))
        self._busy(False)
        failed = [w for w in s.warnings if "could not run" in w]
        if failed and s is not getattr(self, "_warned_score", None):      # once per import, not per re-render
            self._warned_score = s
            QMessageBox.warning(self, "Some AI engines did not run",
                                "This version was made with the older built-in methods for those parts.\n\n"
                                + "\n\n".join(failed))

    # ---------------------------------------------------------------- instruments
    def _fill_voices(self):
        arr = self.project.arrangement
        self.voice_table.setRowCount(len(arr.voices))
        for row, v in enumerate(arr.voices):
            key = f"{v.chip}:{v.voice}"
            self.voice_table.setItem(row, 0, QTableWidgetItem(f"SID {v.chip + 1} voice {v.voice + 1}"))
            self.voice_table.setItem(row, 1, QTableWidgetItem(v.lane.role))
            if v.instrument:
                box = combo([(n, n) for n in LIBRARY])
                box.setCurrentText(v.instrument.name)
                box.currentTextChanged.connect(lambda name, k=key: self.assignments.__setitem__(k, name))
                self.voice_table.setCellWidget(row, 2, box)
            else:
                self.voice_table.removeCellWidget(row, 2)
                self.voice_table.setItem(row, 2, QTableWidgetItem("SID percussion"))
            check = QCheckBox()
            check.setChecked(key not in self.muted)
            check.toggled.connect(lambda on, k=key: self.muted.discard(k) if on else self.muted.add(k))
            self.voice_table.setCellWidget(row, 3, check)

    def _load_instrument(self):
        inst = library_with(self.overrides)[self.edit_name.currentData()]
        for key, w in self.params.items():
            w.blockSignals(True)
            value = getattr(inst, key)
            if isinstance(w, QComboBox):
                w.setCurrentIndex(w.findData(value))
            elif isinstance(w, QCheckBox):
                w.setChecked(value)
            else:
                w.setValue(value)
            w.blockSignals(False)

    def _edit_instrument(self, key: str):
        w = self.params[key]
        value = w.currentData() if isinstance(w, QComboBox) else \
            w.isChecked() if isinstance(w, QCheckBox) else w.value()
        self.overrides.setdefault(self.edit_name.currentData(), {})[key] = value

    # ---------------------------------------------------------------- playback
    def toggle_play(self):
        if self.player.playing:
            self.player.pause()
        else:
            self.player.play()
            if self.player.error:
                QMessageBox.warning(self, "Playback", self.player.error)

    def _switch_ab(self):
        name = self.ab.currentData()
        if name == "original" and "original" not in self.player.tracks:
            self.statusBar().showMessage("There is no original audio to compare (MIDI import).", 4000)
            self.ab.setCurrentIndex(0)
            return
        self.player.current = name

    def _on_tick(self, t: float, block):
        dt = 0.015
        self.led.feed(block, dt)
        self.vu_left.feed(block[0] if block.size else block, dt)
        self.vu_right.feed(block[1] if block.size else block, dt)
        if not self.seek.isSliderDown():
            self.seek.setValue(int(t * 1000))
        total = self.player.length() / 44100
        self.time_label.setText(f"{int(t // 60)}:{int(t % 60):02d} / {int(total // 60)}:{int(total % 60):02d}")
        self.timeline.set_position(t)
        if self.player.playing and self.tabs.currentIndex() == 0:
            self.scroll.ensureVisible(int(150 + t * self.timeline.pps), 0, 200, 0) \
                if t * self.timeline.pps > self.scroll.viewport().width() - 250 else None

    # ---------------------------------------------------------------- files
    def export_dialog(self):
        if not self.project or self.project.remix is None:
            return
        default = str(Path.home() / "Music" / f"{self.project.score.title} (SID).mp3")
        path, chosen = QFileDialog.getSaveFileName(
            self, "Export", default, "MP3 320 kbps (*.mp3);;WAV 24-bit (*.wav);;FLAC (*.flac);;MIDI (*.mid)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".mp3", ".wav", ".flac", ".mid", ".midi"):
            path += "." + chosen.split("*.")[1].rstrip(")")
        if self.mix_timer.isActive():
            self.mix_timer.stop()
            self._apply_mix()
        try:
            export(self.project, path)
            self.statusBar().showMessage(f"Exported {path}", 8000)
            self.log(f"Exported {path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def save_project(self):
        if not self.project:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save project", str(Path.home() / f"{self.project.score.title}.sidproj"),
                                              "SID Alchemist project (*.sidproj)")
        if path:
            self.project.save(path if path.endswith(".sidproj") else path + ".sidproj", self.options())

    def open_project(self, path: str | None = None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open project", str(Path.home()), "Projects (*.sidproj)")
        if not path:
            return
        try:
            project, options = Project.load(path)
        except Exception as exc:
            QMessageBox.warning(self, "SID Alchemist", f"Could not open the project: {exc}")
            return
        self.player.stop()
        self._apply_options(options)
        if options.drums == "original" or options.replace_vocals_only:
            self.log("Stems are not stored in projects; import the song again to use the original drums or backing.")
            options.drums, options.replace_vocals_only = "sid", False
            self._apply_options(options)
        self._run(lambda rep: render(project, options, rep), self._show)

    def _library(self) -> list[str]:
        value = self.settings.value("library", "")
        return [value] if value else []

    def _show_library(self):
        lib = self._library()
        self.library_label.setText(f"Library: {lib[0]}" if lib else "No music library chosen")

    def choose_library(self):
        folder = QFileDialog.getExistingDirectory(self, "Your music folder", str(Path.home() / "Music"))
        if folder:
            self.settings.setValue("library", folder)
            self._show_library()

    # ---------------------------------------------------------------- queue
    def _selected_jobs(self):
        return [self.queue_table.item(i.row(), 0).data(Qt.UserRole)
                for i in self.queue_table.selectionModel().selectedRows()]

    def _refresh_queue(self):
        with self.queue.lock:
            jobs = list(self.queue.jobs)
        self.queue_table.setRowCount(len(jobs))
        for row, j in enumerate(jobs):
            detail = j.error or (j.stage if j.status == "running" else ", ".join(j.outputs))
            for col, text in enumerate((j.source, j.status, f"{j.progress * 100:.0f}%", detail)):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, j.id)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.queue_table.setItem(row, col, item)

    # ---------------------------------------------------------------- window events
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        items = [u.toLocalFile() or u.toString() for u in e.mimeData().urls()]
        if len(items) == 1 and not Path(items[0]).is_dir():
            if items[0].endswith(".sidproj"):
                self.open_project(items[0])
            else:
                self.input.setText(items[0])
                self.convert_source(items[0])
        elif items:
            self.queue_sources(items)

    def closeEvent(self, e):
        self.player.stop()
        if self.task and self.task.isRunning():
            self.task.cancel_event.set()
            self.task.wait(15000)
        self.worker.shutdown()
        super().closeEvent(e)


def dark(app: QApplication):
    app.setStyle("Fusion")
    pal = QPalette()
    for role, colour in ((QPalette.Window, "#23232e"), (QPalette.WindowText, "#e8e8f0"), (QPalette.Base, "#181820"),
                         (QPalette.AlternateBase, "#20202a"), (QPalette.Text, "#e8e8f0"), (QPalette.Button, "#2d2d3b"),
                         (QPalette.ButtonText, "#e8e8f0"), (QPalette.Highlight, "#6c5ce7"),
                         (QPalette.HighlightedText, "#ffffff"), (QPalette.PlaceholderText, "#8a8a9c"),
                         (QPalette.ToolTipBase, "#2d2d3b"), (QPalette.ToolTipText, "#e8e8f0")):
        pal.setColor(role, QColor(colour))
    for role in (QPalette.ButtonText, QPalette.WindowText, QPalette.Text):
        pal.setColor(QPalette.Disabled, role, QColor("#6e6e80"))
    app.setPalette(pal)


def main(argv=None) -> int:
    app = QApplication(argv or sys.argv)
    app.setApplicationName("SID Alchemist")
    app.setDesktopFileName("sid-alchemist")
    dark(app)
    window = MainWindow()
    window.show()
    if len(app.arguments()) > 1:
        arg = app.arguments()[1]
        QTimer.singleShot(0, lambda: window.open_project(arg) if arg.endswith(".sidproj")
                          else window.convert_source(arg))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
