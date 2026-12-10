from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from app.metadata.image_io import load_image
from app.pipeline import process_image
from app.raw_input import (
    apply_restoration_delta,
    decode_pro_raw,
    save_rgb16_tiff,
)


def process_raw_image(
    input_path: str | Path,
    output_path: str | Path,
    debug_dir: str | Path,
    detector: Any | None = None,
    restoration_method: str = "telea",
    mask_expansion: int = 1,
    residual_iterations: int = 2,
    engine_fn: Callable[..., dict[str, Any]] = process_image,
) -> dict[str, Any]:
    source_path = Path(input_path).resolve()
    destination_path = Path(output_path).resolve()
    debug_path = Path(debug_dir).resolve()
    if source_path.suffix.lower() != ".dng":
        raise ValueError("RAW pipeline input must be a DNG file")
    if source_path == destination_path:
        raise ValueError("output_path must not overwrite the original image")
    if destination_path.exists():
        raise FileExistsError(f"output already exists: {destination_path}")
    if source_path.parent == destination_path.parent or source_path.parent in destination_path.parents:
        raise ValueError("output_path must be in a separate directory from the original")
    if destination_path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("DNG processing output must be a 16-bit TIFF")

    decoded = decode_pro_raw(source_path)
    working_rgb8 = np.right_shift(
        decoded.rgb16.astype(np.uint32) + 128, 8
    ).clip(0, 255).astype(np.uint8)
    source_stem = source_path.stem
    debug_path.mkdir(parents=True, exist_ok=True)
    raw_debug_path = debug_path / f"{source_stem}_raw"
    raw_debug_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="logo-remover-raw-") as temporary_dir:
        temporary_root = Path(temporary_dir)
        proxy_input_dir = temporary_root / "input"
        proxy_output_dir = temporary_root / "output"
        proxy_input_dir.mkdir()
        proxy_output_dir.mkdir()
        proxy_input = proxy_input_dir / f"{source_stem}_proxy.png"
        proxy_output = proxy_output_dir / f"{source_stem}_proxy.png"
        Image.fromarray(working_rgb8, mode="RGB").save(proxy_input, format="PNG")

        report = engine_fn(
            proxy_input,
            proxy_output,
            raw_debug_path,
            detector=detector,
            restoration_method=restoration_method,
            mask_expansion=mask_expansion,
            residual_iterations=residual_iterations,
        )
        mask_path = raw_debug_path / f"{source_stem}_proxy_mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise OSError(f"RAW pipeline did not produce a readable mask: {mask_path}")
        restored = load_image(proxy_output)
        restored_rgb8 = cv2.cvtColor(restored.bgr, cv2.COLOR_BGR2RGB)
        if mask.shape != decoded.rgb16.shape[:2]:
            raise ValueError("RAW restoration mask dimensions do not match the DNG")
        result_rgb16 = apply_restoration_delta(
            decoded.rgb16, working_rgb8, restored_rgb8, mask
        )

        save_rgb16_tiff(
            destination_path,
            result_rgb16,
            decoded.metadata,
            source_path=source_path,
        )

    report["input"] = str(source_path)
    report["output"] = str(destination_path)
    report["source_format"] = "Apple ProRAW DNG"
    report["output_format"] = "16-bit TIFF"
    report["decoded_bit_depth"] = 16
    report["processing_working_bit_depth"] = 8
    report_path = raw_debug_path / f"{source_stem}_proxy_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
