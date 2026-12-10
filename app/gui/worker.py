from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal

from app.detection.ocr import PaddleOCRDetector
from app.pipeline import process_image
from app.raw_pipeline import process_raw_image

logger = logging.getLogger(__name__)


def output_path_for_source(source_path: Path, output_dir: Path) -> Path:
    if source_path.suffix.lower() == ".dng":
        return output_dir / f"{source_path.stem}.tiff"
    return output_dir / source_path.name


class BatchWorker(QObject):
    processing = Signal(int, str)
    succeeded = Signal(int, str)
    failed = Signal(int, str)
    batch_finished = Signal(bool)

    def __init__(
        self,
        image_paths: list[Path],
        output_dir: Path,
        debug_dir: Path,
        stop_event: threading.Event,
        process_fn: Callable[..., dict[str, Any]] = process_image,
        detector_factory: Callable[[], Any] | None = None,
        raw_process_fn: Callable[..., dict[str, Any]] = process_raw_image,
    ) -> None:
        super().__init__()
        self.image_paths = image_paths
        self.output_dir = output_dir
        self.debug_dir = debug_dir
        self.stop_event = stop_event
        self.process_fn = process_fn
        self.detector_factory = detector_factory or self._create_detector
        self.raw_process_fn = raw_process_fn

    def run(self) -> None:
        try:
            detector = self.detector_factory()
        except Exception as error:
            logger.exception("Unable to initialize the local OCR detector")
            for index, image_path in enumerate(self.image_paths):
                if self.stop_event.is_set():
                    self.batch_finished.emit(True)
                    return
                self.failed.emit(index, str(error))
            self.batch_finished.emit(False)
            return

        cancelled = False
        for index, image_path in enumerate(self.image_paths):
            if self.stop_event.is_set():
                cancelled = True
                break
            self.processing.emit(index, image_path.name)
            output_path = output_path_for_source(image_path, self.output_dir)
            try:
                processor = (
                    self.raw_process_fn
                    if image_path.suffix.lower() == ".dng"
                    else self.process_fn
                )
                processor(
                    image_path,
                    output_path,
                    self.debug_dir,
                    detector=detector,
                    restoration_method="telea",
                    mask_expansion=1,
                    residual_iterations=2,
                )
            except Exception as error:
                logger.exception("Failed to process %s", image_path)
                self.failed.emit(index, str(error))
            else:
                self.succeeded.emit(index, str(output_path))

        self.batch_finished.emit(cancelled or self.stop_event.is_set())

    @staticmethod
    def _create_detector() -> PaddleOCRDetector:
        project_root = Path(__file__).resolve().parents[2]
        models_dir = project_root / "models"
        return PaddleOCRDetector(
            model_dir=models_dir,
            dictionary_path=models_dir / "bicycle_brands.json",
            enable_dictionary_rescan=True,
            enable_wheel_scan=True,
        )
