import os
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEventLoop, QThread, QTimer
from PySide6.QtWidgets import QApplication

from app.gui.main_window import MainWindow
from app.gui.worker import BatchWorker, output_path_for_source
from app.pipeline import process_image


@pytest.fixture(scope="module")
def qt_app():
    application = QApplication.instance() or QApplication([])
    yield application


def _write_image(path, color=(110, 125, 140)):
    Image.new("RGB", (48, 32), color).save(path)


def test_folder_loading_thumbnails_preview_and_synchronized_zoom(tmp_path, qt_app):
    source_dir = tmp_path / "input"
    source_dir.mkdir()
    _write_image(source_dir / "first.png")
    _write_image(source_dir / "second.png", (90, 130, 170))
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    _write_image(result_dir / "first.png", (120, 110, 100))
    window = MainWindow(
        input_dir=source_dir,
        output_dir=result_dir,
        debug_dir=tmp_path / "debug",
    )
    window.resize(1100, 700)
    window.show()
    qt_app.processEvents()

    assert window.photo_list.count() == 2
    assert window.photos[0].thumbnail is not None
    assert window.original_panel.view.has_image
    assert window.result_panel.view.has_image

    window.original_panel.view.view_changed.emit(1.7, 0.3, 0.6)
    assert window.result_panel.view.relative_zoom == pytest.approx(1.7)
    assert window.result_panel.view._image_center.x() == pytest.approx(0.3)
    assert window.result_panel.view._image_center.y() == pytest.approx(0.6)
    window.photo_list.setCurrentRow(1)
    assert not window.result_panel.view.has_image
    assert window.result_panel.view.relative_zoom == pytest.approx(1.0)
    window.close()


def test_dng_folder_entry_uses_raw_preview_and_tiff_output(
    tmp_path, qt_app, monkeypatch
):
    import app.gui.main_window as main_window

    source_dir = tmp_path / "input"
    source_dir.mkdir()
    (source_dir / "raw.DNG").write_bytes(b"fixture")
    monkeypatch.setattr(
        main_window, "load_photo_thumbnail", lambda path: np.full((8, 8, 3), 80, np.uint8)
    )
    monkeypatch.setattr(
        main_window, "load_photo_preview", lambda path: np.full((12, 16, 3), 90, np.uint8)
    )
    window = MainWindow(
        input_dir=source_dir,
        output_dir=tmp_path / "results",
        debug_dir=tmp_path / "debug",
    )

    assert window.photo_list.count() == 1
    assert window.photos[0].output_path.name == "raw.tiff"
    assert window.original_panel.view.has_image
    assert output_path_for_source(source_dir / "bike.JPG", tmp_path) == (
        tmp_path / "bike.JPG"
    )
    window.close()


def test_main_window_loads_supplied_proraw_dng(tmp_path, qt_app):
    sample = Path(__file__).resolve().parents[1] / "input" / "IMG_7814.DNG"
    if not sample.is_file():
        pytest.skip("local Apple ProRAW validation sample is not present")

    window = MainWindow(
        input_dir=sample.parent,
        output_dir=tmp_path / "results",
        debug_dir=tmp_path / "debug",
    )

    assert window.photo_list.count() == 1
    assert window.photos[0].output_path.name == "IMG_7814.tiff"
    assert window.photos[0].thumbnail is not None
    assert window.original_panel.view.has_image
    displayed = window.original_panel.view._pixmap_item.pixmap().size()
    assert (displayed.width(), displayed.height()) == (6048, 8064)
    window.close()


def test_batch_worker_continues_after_failure_and_reports_success(tmp_path):
    inputs = [tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"]
    calls = []

    def process_fn(source, output, debug, **kwargs):
        calls.append((source.name, kwargs))
        if source.name == "b.png":
            raise RuntimeError("synthetic failure")
        return {}

    worker = BatchWorker(
        inputs,
        tmp_path / "results",
        tmp_path / "debug",
        threading.Event(),
        process_fn=process_fn,
        detector_factory=lambda: object(),
    )
    successes = []
    failures = []
    finished = []
    worker.succeeded.connect(lambda index, path: successes.append((index, path)))
    worker.failed.connect(lambda index, message: failures.append((index, message)))
    worker.batch_finished.connect(finished.append)

    worker.run()

    assert [name for name, _ in calls] == ["a.png", "b.png", "c.png"]
    assert [index for index, _ in successes] == [0, 2]
    assert failures == [(1, "synthetic failure")]
    assert finished == [False]
    assert calls[0][1] == {
        "detector": calls[0][1]["detector"],
        "restoration_method": "telea",
        "mask_expansion": 1,
        "residual_iterations": 2,
    }


def test_batch_worker_cancels_before_starting_photos(tmp_path):
    stop_event = threading.Event()
    processed = []
    successes = []

    def process_fn(source, output, debug, **kwargs):
        processed.append(source.name)
        stop_event.set()
        return {}

    worker = BatchWorker(
        [tmp_path / "a.png", tmp_path / "b.png"],
        tmp_path / "results",
        tmp_path / "debug",
        stop_event,
        process_fn=process_fn,
        detector_factory=lambda: object(),
    )
    finished = []
    worker.succeeded.connect(lambda index, path: successes.append(index))
    worker.batch_finished.connect(finished.append)

    worker.run()

    assert processed == ["a.png"]
    assert successes == [0]
    assert finished == [True]


def test_batch_worker_routes_dng_to_16bit_tiff_processor(tmp_path):
    source = tmp_path / "photo.DNG"
    calls = []

    def reject_jpeg_handler(*args, **kwargs):
        raise AssertionError("DNG must use the RAW processing adapter")

    def raw_handler(input_path, output_path, debug_dir, **kwargs):
        calls.append((input_path, output_path, kwargs))
        return {}

    worker = BatchWorker(
        [source],
        tmp_path / "results",
        tmp_path / "debug",
        threading.Event(),
        process_fn=reject_jpeg_handler,
        detector_factory=lambda: object(),
        raw_process_fn=raw_handler,
    )
    successes = []
    worker.succeeded.connect(lambda index, path: successes.append(path))

    worker.run()

    assert calls[0][1] == tmp_path / "results" / "photo.tiff"
    assert calls[0][2]["restoration_method"] == "telea"
    assert successes == [str(tmp_path / "results" / "photo.tiff")]


def test_batch_worker_output_matches_existing_pipeline(tmp_path):
    source_dir = tmp_path / "input"
    source_dir.mkdir()
    source = source_dir / "marked.png"
    direct_source_dir = tmp_path / "direct_input"
    direct_source_dir.mkdir()
    direct_source = direct_source_dir / source.name
    _write_image(source)
    direct_source.write_bytes(source.read_bytes())
    original_hash = source.read_bytes()
    batch_output_dir = tmp_path / "batch"
    successes = []

    class NoTextDetector:
        def detect(self, image):
            return []

    worker = BatchWorker(
        [source],
        batch_output_dir,
        tmp_path / "batch_debug",
        threading.Event(),
        detector_factory=NoTextDetector,
    )
    worker.succeeded.connect(lambda index, output: successes.append(output))
    worker.run()
    direct_output = tmp_path / "direct" / source.name
    process_image(
        direct_source,
        direct_output,
        tmp_path / "direct_debug",
        detector=NoTextDetector(),
        restoration_method="telea",
        mask_expansion=1,
        residual_iterations=2,
    )

    assert successes == [str(batch_output_dir / source.name)]
    assert (batch_output_dir / source.name).read_bytes() == direct_output.read_bytes()
    assert source.read_bytes() == original_hash


def test_batch_worker_keeps_qt_event_loop_responsive(tmp_path, qt_app):
    def slow_process(*args, **kwargs):
        time.sleep(0.12)
        return {}

    worker = BatchWorker(
        [tmp_path / "slow.png"],
        tmp_path / "results",
        tmp_path / "debug",
        threading.Event(),
        process_fn=slow_process,
        detector_factory=lambda: object(),
    )
    thread = QThread()
    worker.moveToThread(thread)
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(5)
    ticks = []
    timer.timeout.connect(lambda: ticks.append(None))
    thread.started.connect(worker.run)
    worker.batch_finished.connect(thread.quit)
    worker.batch_finished.connect(worker.deleteLater)
    thread.finished.connect(loop.quit)
    timer.start()
    thread.start()
    QTimer.singleShot(2000, loop.quit)
    loop.exec()
    thread.wait()
    timer.stop()

    assert ticks
