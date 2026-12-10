from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app.gui.image_view import ImageView
from app.gui.worker import BatchWorker, output_path_for_source
from app.hdr import save_hdr_version
from app.raw_input import load_photo_preview, load_photo_thumbnail

logger = logging.getLogger(__name__)
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".dng"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PhotoEntry:
    source_path: Path
    output_path: Path
    status: str = "Pending"
    hdr_path: Path | None = None
    thumbnail: QPixmap | None = None


class PhotoPanel(QWidget):
    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        heading = QLabel(title)
        heading.setObjectName("panelTitle")
        layout.addWidget(heading)
        self.view = ImageView()
        layout.addWidget(self.view, 1)


class MainWindow(QMainWindow):
    def __init__(
        self,
        input_dir: Path | None = None,
        output_dir: Path | None = None,
        debug_dir: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.input_dir = Path(input_dir or PROJECT_ROOT / "input").resolve()
        self.output_dir = Path(
            output_dir or PROJECT_ROOT / "Ready Results"
        ).resolve()
        self.debug_dir = Path(
            debug_dir or PROJECT_ROOT / "debug" / "desktop_ui"
        ).resolve()
        self.photos: list[PhotoEntry] = []
        self._thread: QThread | None = None
        self._worker: BatchWorker | None = None
        self._stop_event: threading.Event | None = None
        self._hdr_preview_active = False

        self.setWindowTitle("Logo Remover")
        self.setMinimumSize(900, 600)
        self.resize(1440, 900)
        self._build_ui()
        self._apply_theme()
        self.load_folder(self.input_dir)

    def _build_ui(self) -> None:
        toolbar = QToolBar("Main toolbar", self)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(toolbar)

        self.open_folder_button = self._toolbar_button("Open Folder")
        self.process_all_button = self._toolbar_button("Process All")
        self.hdr_button = self._toolbar_button("HDR", checkable=True)
        self.open_results_button = self._toolbar_button("Open Results")
        self.stop_button = self._toolbar_button("Stop")
        self.stop_button.setEnabled(False)
        for button in (
            self.open_folder_button,
            self.process_all_button,
            self.hdr_button,
            self.open_results_button,
            self.stop_button,
        ):
            toolbar.addWidget(button)

        outer_splitter = QSplitter(Qt.Orientation.Horizontal)
        outer_splitter.setChildrenCollapsible(False)
        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(12, 12, 8, 12)
        sidebar_title = QLabel("PHOTOGRAPHS")
        sidebar_title.setObjectName("sectionTitle")
        sidebar_layout.addWidget(sidebar_title)
        self.photo_list = QListWidget()
        self.photo_list.setObjectName("photoList")
        sidebar_layout.addWidget(self.photo_list, 1)
        sidebar.setMinimumWidth(220)
        outer_splitter.addWidget(sidebar)

        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(10, 12, 12, 12)
        workspace_layout.setSpacing(10)

        image_splitter = QSplitter(Qt.Orientation.Horizontal)
        image_splitter.setChildrenCollapsible(False)
        self.original_panel = PhotoPanel("Original")
        self.result_panel = PhotoPanel("Unbranded")
        image_splitter.addWidget(self.original_panel)
        image_splitter.addWidget(self.result_panel)
        image_splitter.setStretchFactor(0, 1)
        image_splitter.setStretchFactor(1, 1)
        workspace_layout.addWidget(image_splitter, 1)

        zoom_controls = QHBoxLayout()
        zoom_controls.addStretch(1)
        self.fit_button = QPushButton("Fit to Window")
        self.actual_size_button = QPushButton("100%")
        zoom_controls.addWidget(self.fit_button)
        zoom_controls.addWidget(self.actual_size_button)
        workspace_layout.addLayout(zoom_controls)
        outer_splitter.addWidget(workspace)
        outer_splitter.setStretchFactor(0, 0)
        outer_splitter.setStretchFactor(1, 1)
        outer_splitter.setSizes([280, 1160])
        self.setCentralWidget(outer_splitter)

        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.status_label = QLabel("Ready")
        self.current_file_label = QLabel("No photograph selected")
        self.failed_label = QLabel("Failed: 0")
        self.progress_label = QLabel("0 / 0 (0%)")
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setRange(0, 100)
        status_bar.addWidget(self.status_label, 1)
        status_bar.addWidget(self.current_file_label)
        status_bar.addPermanentWidget(self.failed_label)
        status_bar.addPermanentWidget(self.progress_bar)
        status_bar.addPermanentWidget(self.progress_label)

        self.open_folder_button.clicked.connect(self._choose_folder)
        self.process_all_button.clicked.connect(self.process_all)
        self.hdr_button.toggled.connect(self._toggle_hdr_preview)
        self.open_results_button.clicked.connect(self._open_results)
        self.stop_button.clicked.connect(self.stop_batch)
        self.photo_list.currentRowChanged.connect(self._select_photo)
        self.fit_button.clicked.connect(self._fit_both)
        self.actual_size_button.clicked.connect(self._show_actual_size)
        self.original_panel.view.view_changed.connect(self._sync_result_view)
        self.result_panel.view.view_changed.connect(self._sync_original_view)

    @staticmethod
    def _toolbar_button(text: str, checkable: bool = False) -> QPushButton:
        button = QPushButton(text)
        button.setCheckable(checkable)
        button.setMinimumHeight(34)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #202326; color: #e6e9eb; }
            QToolBar { background: #292d31; border: 0; spacing: 8px; padding: 8px 12px; }
            QPushButton { background: #343a40; border: 1px solid #454c52; border-radius: 5px;
                          padding: 7px 14px; color: #f0f2f3; }
            QPushButton:hover { background: #41494f; }
            QPushButton:disabled { color: #777e83; background: #2a2e32; }
            QPushButton:checked { background: #287b52; border-color: #3ca66e; }
            QLabel#sectionTitle { color: #9da6ac; font-size: 11px; font-weight: 700; }
            QLabel#panelTitle { color: #bac1c6; font-size: 13px; font-weight: 600; padding-left: 2px; }
            QListWidget { background: #24282c; border: 1px solid #343a3f; border-radius: 6px; }
            QListWidget::item { border-bottom: 1px solid #343a3f; padding: 4px; }
            QListWidget::item:selected { background: #303a35; }
            QSplitter::handle { background: #363b40; }
            QProgressBar { background: #343a40; border: 0; border-radius: 4px; height: 8px;
                           text-visible: false; }
            QProgressBar::chunk { background: #39a96b; border-radius: 4px; }
            QStatusBar { background: #292d31; color: #aeb6bb; }
            """
        )

    def load_folder(self, folder: str | Path) -> None:
        selected_folder = Path(folder).resolve()
        if not selected_folder.is_dir():
            self.status_label.setText(f"Folder not found: {selected_folder}")
            return
        if selected_folder == self.output_dir or selected_folder in self.output_dir.parents:
            self.status_label.setText(
                "Choose an input folder that does not contain the results folder."
            )
            return
        self.input_dir = selected_folder
        self.photos.clear()
        self.photo_list.clear()
        candidates = sorted(
            (
                path
                for path in selected_folder.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
            ),
            key=lambda path: path.name.casefold(),
        )
        for source_path in candidates:
            entry = PhotoEntry(
                source_path=source_path,
                output_path=output_path_for_source(source_path, self.output_dir),
            )
            self.photos.append(entry)
            self._add_photo_row(entry)

        self.photo_list.setCurrentRow(0 if self.photos else -1)
        self._update_progress()
        if self.photos:
            self.status_label.setText(f"Loaded {len(self.photos)} photographs")
        else:
            self._clear_previews()
            self.status_label.setText("No supported photographs in this folder")

    def _add_photo_row(self, entry: PhotoEntry) -> None:
        item = QListWidgetItem()
        item.setSizeHint(self._row_size())
        self.photo_list.addItem(item)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(5, 4, 5, 4)
        thumbnail = QLabel()
        thumbnail.setFixedSize(68, 52)
        thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumbnail.setStyleSheet("background: #191c1f; border-radius: 3px;")
        try:
            thumbnail_bgr = load_photo_thumbnail(entry.source_path)
            rgb = cv2.cvtColor(thumbnail_bgr, cv2.COLOR_BGR2RGB)
            thumbnail.setPixmap(
                QPixmap.fromImage(_array_to_qimage(rgb)).scaled(
                    thumbnail.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        except Exception as error:
            logger.warning("Unable to create thumbnail for %s: %s", entry.source_path, error)
            thumbnail.setText("Preview unavailable")
            thumbnail.setToolTip(str(error))
        row_layout.addWidget(thumbnail)
        labels = QVBoxLayout()
        filename = QLabel(entry.source_path.name)
        filename.setToolTip(str(entry.source_path))
        filename.setWordWrap(True)
        status = QLabel(entry.status)
        status.setObjectName("photoStatus")
        labels.addWidget(filename)
        labels.addWidget(status)
        labels.addStretch(1)
        row_layout.addLayout(labels, 1)
        item.setData(Qt.ItemDataRole.UserRole, len(self.photos) - 1)
        self.photo_list.setItemWidget(item, row)
        entry.thumbnail = thumbnail.pixmap()

    @staticmethod
    def _row_size():
        from PySide6.QtCore import QSize

        return QSize(240, 66)

    def _set_photo_status(self, index: int, status: str) -> None:
        entry = self.photos[index]
        entry.status = status
        item = self.photo_list.item(index)
        row = self.photo_list.itemWidget(item)
        if row is not None:
            status_label = row.findChild(QLabel, "photoStatus")
            if status_label is not None:
                status_label.setText(status)
                status_label.setStyleSheet(
                    "color: #39b875;" if status == "Completed" else
                    "color: #e2a45b;" if status in {"Failed", "Cancelled"} else
                    "color: #72a8e8;" if status == "Processing" else
                    "color: #9da6ac;"
                )

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Open Folder", str(self.input_dir)
        )
        if folder:
            self.load_folder(folder)

    def _select_photo(self, index: int) -> None:
        if index < 0 or index >= len(self.photos):
            self._clear_previews()
            self.current_file_label.setText("No photograph selected")
            return
        self.hdr_button.blockSignals(True)
        self.hdr_button.setChecked(False)
        self.hdr_button.blockSignals(False)
        self._hdr_preview_active = False
        self._display_entry(self.photos[index])

    def _display_entry(self, entry: PhotoEntry) -> None:
        try:
            original = load_photo_preview(entry.source_path)
            self.original_panel.view.set_image(_bgr_to_qimage(original))
            result_path = entry.output_path if entry.output_path.is_file() else None
            if result_path is not None:
                result = load_photo_preview(result_path)
                self.result_panel.view.set_image(_bgr_to_qimage(result))
            else:
                self.result_panel.view.set_image(None, "No unbranded result yet")
            self.current_file_label.setText(entry.source_path.name)
            self.status_label.setText(
                "Completed result loaded" if result_path else "Original loaded"
            )
        except Exception as error:
            logger.exception("Unable to display %s", entry.source_path)
            self._clear_previews()
            self.status_label.setText(f"Unable to preview {entry.source_path.name}: {error}")
        self._fit_both()

    def _clear_previews(self) -> None:
        self.original_panel.view.set_image(None)
        self.result_panel.view.set_image(None)

    def _toggle_hdr_preview(self, checked: bool) -> None:
        index = self.photo_list.currentRow()
        if index < 0 or index >= len(self.photos):
            self.hdr_button.setChecked(False)
            return
        entry = self.photos[index]
        if not checked:
            self._hdr_preview_active = False
            self._display_entry(entry)
            return

        try:
            if entry.hdr_path is None:
                enhancement_source = (
                    entry.output_path
                    if entry.output_path.is_file()
                    else entry.source_path
                )
                hdr_suffix = (
                    ".tiff"
                    if enhancement_source.suffix.lower() == ".dng"
                    else enhancement_source.suffix
                )
                hdr_path = self.output_dir / (
                    f"{enhancement_source.stem}_HDR{hdr_suffix}"
                )
                if hdr_path.resolve() in {
                    entry.source_path.resolve(),
                    entry.output_path.resolve(),
                }:
                    raise ValueError("HDR output path collides with an existing image")
                if hdr_path.exists():
                    entry.hdr_path = hdr_path
                else:
                    entry.hdr_path = save_hdr_version(enhancement_source, hdr_path)
            hdr_image = load_photo_preview(entry.hdr_path)
            self.result_panel.view.set_image(_bgr_to_qimage(hdr_image))
            self._hdr_preview_active = True
            self.current_file_label.setText(f"{entry.source_path.name} — HDR")
            self.status_label.setText("HDR-style tone mapping preview")
            self._fit_both()
        except Exception as error:
            logger.exception("Unable to create HDR preview for %s", entry.source_path)
            self.hdr_button.blockSignals(True)
            self.hdr_button.setChecked(False)
            self.hdr_button.blockSignals(False)
            self._hdr_preview_active = False
            self.status_label.setText(f"HDR failed: {error}")

    def _fit_both(self) -> None:
        self.original_panel.view.fit_to_window()
        self.result_panel.view.fit_to_window()

    def _show_actual_size(self) -> None:
        self.original_panel.view.zoom_to_actual_pixels()
        self.result_panel.view.zoom_to_actual_pixels()

    def _sync_result_view(self, zoom: float, center_x: float, center_y: float) -> None:
        self.result_panel.view.set_relative_view(zoom, center_x, center_y)

    def _sync_original_view(self, zoom: float, center_x: float, center_y: float) -> None:
        self.original_panel.view.set_relative_view(zoom, center_x, center_y)

    def process_all(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        if not self.photos:
            self.status_label.setText("Load a folder containing photographs first")
            return
        if self.input_dir == self.output_dir or self.input_dir in self.output_dir.parents:
            self.status_label.setText(
                "Input folder must not contain the results folder."
            )
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(len(self.photos)):
            self._set_photo_status(index, "Pending")
        self._stop_event = threading.Event()
        self._thread = QThread(self)
        self._worker = BatchWorker(
            [entry.source_path for entry in self.photos],
            self.output_dir,
            self.debug_dir,
            self._stop_event,
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.processing.connect(self._on_processing)
        self._worker.succeeded.connect(self._on_succeeded)
        self._worker.failed.connect(self._on_failed)
        self._worker.batch_finished.connect(self._on_batch_finished)
        self._worker.batch_finished.connect(self._thread.quit)
        self._worker.batch_finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.start()
        self.open_folder_button.setEnabled(False)
        self.process_all_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Processing photographs")

    def stop_batch(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
            self.stop_button.setEnabled(False)
            self.status_label.setText("Stopping after the current photograph…")

    def _on_processing(self, index: int, filename: str) -> None:
        self._set_photo_status(index, "Processing")
        self.current_file_label.setText(filename)
        self.status_label.setText("Processing")
        self._update_progress()

    def _on_succeeded(self, index: int, output_path: str) -> None:
        self._set_photo_status(index, "Completed")
        self.photos[index].output_path = Path(output_path)
        self._update_progress()
        if self.photo_list.currentRow() == index:
            self._select_photo(index)

    def _on_failed(self, index: int, message: str) -> None:
        self._set_photo_status(index, "Failed")
        self._update_progress()
        self.status_label.setText(
            f"Failed: {self.photos[index].source_path.name} — {message}"
        )

    def _on_batch_finished(self, cancelled: bool) -> None:
        for index, entry in enumerate(self.photos):
            if entry.status in {"Pending", "Processing"}:
                self._set_photo_status(index, "Cancelled" if cancelled else "Failed")
        self._update_progress()
        self.stop_button.setEnabled(False)
        self.open_folder_button.setEnabled(True)
        self.process_all_button.setEnabled(True)
        self.status_label.setText(
            "Batch cancelled safely" if cancelled else "Batch processing finished"
        )

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self._stop_event = None

    def _update_progress(self) -> None:
        total = len(self.photos)
        completed = sum(entry.status == "Completed" for entry in self.photos)
        failed = sum(entry.status == "Failed" for entry in self.photos)
        terminal = sum(
            entry.status in {"Completed", "Failed", "Cancelled"}
            for entry in self.photos
        )
        percent = round(100 * terminal / total) if total else 0
        self.failed_label.setText(f"Failed: {failed}")
        self.progress_bar.setValue(percent)
        self.progress_label.setText(f"{completed} / {total} ({percent}%)")

    def _open_results(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(self.output_dir))
        except (AttributeError, OSError) as error:
            logger.exception("Unable to open the results directory")
            self.status_label.setText(f"Unable to open results folder: {error}")


def _bgr_to_qimage(image_bgr: np.ndarray) -> QImage:
    return _array_to_qimage(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def _array_to_qimage(image_rgb: np.ndarray) -> QImage:
    height, width, channels = image_rgb.shape
    if channels != 3:
        raise ValueError("preview image must have three RGB channels")
    return QImage(
        image_rgb.data,
        width,
        height,
        image_rgb.strides[0],
        QImage.Format.Format_RGB888,
    ).copy()
