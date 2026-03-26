#!/usr/bin/env python
# coding: utf-8
"""
Multi-Model OCR Desktop App
Models:
  - Qwen2.5 VL 3B  → via Ollama (pull: ollama pull qwen2.5vl:3b)
  - Moondream2     → via HuggingFace transformers (auto-downloads ~1.7GB)
Built with PySide6.
"""
import sys

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTextEdit,
    QFrame, QRadioButton, QButtonGroup, QProgressBar, QMessageBox,
    QComboBox
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap

from models.qwen_ocr import QwenOCR
from models.florence_ocr import FlorenceOCR


# ──────────────────────────────────────────────
#  Worker Thread — keeps UI responsive
# ──────────────────────────────────────────────
class InferenceWorker(QThread):
    result_ready    = Signal(str)
    error_occurred  = Signal(str)
    progress_update = Signal(str)

    def __init__(self, model, image_path: str, mode: str):
        super().__init__()
        self.model      = model
        self.image_path = image_path
        self.mode       = mode

    def run(self):
        try:
            self.model.on_progress = lambda msg: self.progress_update.emit(msg)
            self.progress_update.emit("Loading model...")
            self.model.load()
            self.progress_update.emit("Processing image...")
            result = self.model.run(self.image_path, self.mode)
            self.progress_update.emit("Done.")
            self.result_ready.emit(result)
            self.model.unload()
        except Exception as e:
            self.error_occurred.emit(str(e))


# ──────────────────────────────────────────────
#  Main Window
# ──────────────────────────────────────────────
class MainWindow(QMainWindow):
    MODELS = {
        "Qwen 2.5 VL 3B (Ollama)": QwenOCR,
        "Florence-2 Base (Local)":  FlorenceOCR,
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Multi-Model OCR")
        self.setMinimumSize(950, 620)

        self.image_path: str | None = None
        self.worker: InferenceWorker | None = None

        # Instantiate models — lightweight until load() is called
        self.model_instances = {
            name: cls() for name, cls in self.MODELS.items()
        }

        self._build_ui()

    # ── UI ────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Sidebar ──
        sidebar = QFrame()
        sidebar.setFixedWidth(280)
        sidebar.setStyleSheet("background:#1a1f2e; border-right:1px solid #2d3748;")
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(20, 24, 20, 24)
        sl.setSpacing(16)

        title = QLabel("🔍 Multi OCR")
        title.setStyleSheet("font-size:17px; font-weight:700; color:#e2e8f0;")
        sl.addWidget(title)

        hint = QLabel("Qwen: needs Ollama\nFlorence-2: auto-downloads (~270MB)")
        hint.setStyleSheet("color:#64748b; font-size:10px;")
        sl.addWidget(hint)

        sl.addWidget(self._divider())

        # Model selector
        sl.addWidget(self._section("MODEL"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(list(self.MODELS.keys()))
        self.model_combo.setStyleSheet("""
            QComboBox {
                background:#1e293b; border:1px solid #334155;
                border-radius:6px; padding:6px 10px; color:#e2e8f0;
            }
            QComboBox QAbstractItemView {
                background:#1e293b; color:#e2e8f0;
                selection-background-color:#4f46e5;
            }
        """)
        sl.addWidget(self.model_combo)

        # Mode selector
        sl.addWidget(self._section("MODE"))
        self.mode_group = QButtonGroup()
        for i, mode in enumerate(["Full Page OCR", "Text Spotting"]):
            rb = QRadioButton(mode)
            rb.setChecked(i == 0)
            rb.setStyleSheet("color:#cbd5e1;")
            self.mode_group.addButton(rb, i)
            sl.addWidget(rb)

        sl.addWidget(self._divider())

        # Image upload
        sl.addWidget(self._section("IMAGE"))
        self.upload_btn = QPushButton("📁  Choose Image")
        self.upload_btn.setStyleSheet(self._btn_style("secondary"))
        self.upload_btn.clicked.connect(self._choose_image)
        sl.addWidget(self.upload_btn)

        self.image_preview = QLabel("No image selected")
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setMinimumHeight(160)
        self.image_preview.setStyleSheet(
            "border:1px dashed #334155; border-radius:8px; color:#475569; font-size:12px;"
        )
        sl.addWidget(self.image_preview)

        sl.addWidget(self._divider())

        self.run_btn = QPushButton("▶  Extract Text")
        self.run_btn.setStyleSheet(self._btn_style("primary"))
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._run_inference)
        sl.addWidget(self.run_btn)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setStyleSheet("""
            QProgressBar { background:#1e293b; border:none; border-radius:4px; height:6px; }
            QProgressBar::chunk { background:#4f46e5; border-radius:4px; }
        """)
        sl.addWidget(self.progress)

        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color:#64748b; font-size:11px;")
        sl.addWidget(self.status_label)

        sl.addStretch()

        # ── Result panel ──
        result_panel = QFrame()
        result_panel.setStyleSheet("background:#0f1117;")
        rl = QVBoxLayout(result_panel)
        rl.setContentsMargins(24, 24, 24, 24)
        rl.setSpacing(12)

        header = QHBoxLayout()
        result_title = QLabel("Extracted Text")
        result_title.setStyleSheet("font-size:15px; font-weight:700; color:#e2e8f0;")
        header.addWidget(result_title)
        header.addStretch()

        clear_btn = QPushButton("Clear")
        clear_btn.setStyleSheet(self._btn_style("secondary"))
        clear_btn.setFixedWidth(70)
        clear_btn.clicked.connect(lambda: self.result_text.clear())
        header.addWidget(clear_btn)
        rl.addLayout(header)

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText(
            "Results appear here after running extraction.\n\n"
            "Steps:\n"
            "1. Choose an image\n"
            "2. Pick a model and mode\n"
            "3. Click Extract Text\n\n"
            "Note — before first run:\n"
            "  Qwen:      ollama pull qwen2.5vl:3b\n"
            "  Florence-2: downloads automatically (~270MB)"
        )
        self.result_text.setStyleSheet("""
            QTextEdit {
                background:#1a1f2e; border:1px solid #2d3748;
                border-radius:8px; padding:12px; color:#e2e8f0;
                font-family: 'Consolas', monospace; font-size:12px;
            }
        """)
        rl.addWidget(self.result_text)

        root.addWidget(sidebar)
        root.addWidget(result_panel)

    def _section(self, text):
        lbl = QLabel(text)
        lbl.setStyleSheet("color:#94a3b8; font-size:11px; font-weight:600; letter-spacing:1px;")
        return lbl

    def _divider(self):
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("background:#2d3748; max-height:1px;")
        return line

    def _btn_style(self, kind):
        if kind == "primary":
            return """
                QPushButton { background:#4f46e5; color:white; border:none;
                    border-radius:8px; padding:10px 18px; font-weight:600; font-size:13px; }
                QPushButton:hover { background:#6366f1; }
                QPushButton:disabled { background:#374151; color:#6b7280; }
            """
        return """
            QPushButton { background:#1e293b; color:#94a3b8; border:1px solid #334155;
                border-radius:8px; padding:8px 14px; }
            QPushButton:hover { background:#334155; color:#e2e8f0; }
        """

    # ── Slots ─────────────────────────────────
    def _choose_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if path:
            self.image_path = path
            pixmap = QPixmap(path).scaled(240, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_preview.setPixmap(pixmap)
            self.run_btn.setEnabled(True)
            self.status_label.setText("Image loaded ✓")

    def _run_inference(self):
        if not self.image_path:
            QMessageBox.warning(self, "No Image", "Please select an image first.")
            return

        model_name  = self.model_combo.currentText()
        checked_btn = self.mode_group.checkedButton()
        mode        = checked_btn.text() if checked_btn else "Full Page OCR"
        model       = self.model_instances[model_name]

        self.run_btn.setEnabled(False)
        self.upload_btn.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.progress.setVisible(True)
        self.status_label.setText("Starting...")

        self.worker = InferenceWorker(model, self.image_path, mode)
        self.worker.result_ready.connect(self._on_result)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.progress_update.connect(self.status_label.setText)
        self.worker.start()

    def _on_result(self, text):
        self.result_text.setPlainText(text)
        self._re_enable()
        self.status_label.setText("Done ✓")

    def _on_error(self, error):
        QMessageBox.critical(self, "Error", error)
        self._re_enable()
        self.status_label.setText("Error ✗")

    def _re_enable(self):
        self.run_btn.setEnabled(True)
        self.upload_btn.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.progress.setVisible(False)


# ── Entry point ───────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())