from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin


@dataclass
class ImageMetadata:
    image_format: str
    exif: bytes
    icc_profile: bytes | None
    xmp: bytes | None
    info: dict[str, Any]
    jpeg_markers: tuple[bytes, ...] = ()
    source_format: str | None = None
    source_frame_count: int = 1


@dataclass
class LoadedImage:
    bgr: np.ndarray
    alpha: np.ndarray | None
    metadata: ImageMetadata


def load_image(path: str | Path) -> LoadedImage:
    image_path = Path(path)
    with Image.open(image_path) as source:
        source_format = source.format
        image_format = "JPEG" if source_format == "MPO" else source_format
        if image_format not in {"JPEG", "PNG", "TIFF", "WEBP"}:
            raise ValueError(f"unsupported image format: {source_format}")
        frame_count = getattr(source, "n_frames", 1)
        source.load()
        info = dict(source.info)
        exif = source.getexif().tobytes()
        rgba = source.convert("RGBA")
        pixels = np.asarray(rgba)
        rgb = pixels[:, :, :3]
        alpha = pixels[:, :, 3].copy() if "A" in source.getbands() or "transparency" in info else None
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        markers = _jpeg_metadata_markers(image_path.read_bytes()) if image_format == "JPEG" else ()
        if source_format == "MPO":
            markers = tuple(
                marker
                for marker in markers
                if not (marker[1] == 0xE2 and marker[4:8] == b"MPF\x00")
            )
        metadata = ImageMetadata(
            image_format=image_format,
            exif=exif,
            icc_profile=info.get("icc_profile"),
            xmp=info.get("xmp"),
            info=info,
            jpeg_markers=markers,
            source_format=source_format,
            source_frame_count=frame_count,
        )
    return LoadedImage(bgr, alpha, metadata)


def save_image(
    path: str | Path,
    bgr: np.ndarray,
    metadata: ImageMetadata,
    alpha: np.ndarray | None = None,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    expected_suffixes = {
        "JPEG": {".jpg", ".jpeg"},
        "PNG": {".png"},
        "TIFF": {".tif", ".tiff"},
        "WEBP": {".webp"},
    }
    if output_path.suffix.lower() not in expected_suffixes[metadata.image_format]:
        raise ValueError(
            f"output extension must match input format {metadata.image_format}"
        )
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    if alpha is not None:
        if alpha.shape != bgr.shape[:2]:
            raise ValueError("alpha dimensions must match the image")
        pixels = np.dstack((rgb, alpha))
        image = Image.fromarray(pixels, mode="RGBA")
    else:
        image = Image.fromarray(rgb, mode="RGB")

    format_name = metadata.image_format
    options: dict[str, Any] = {}
    if format_name == "JPEG":
        options["quality"] = 95
        encoded = BytesIO()
        image.save(encoded, format="JPEG", **options)
        output_path.write_bytes(
            _restore_jpeg_metadata(encoded.getvalue(), metadata.jpeg_markers)
        )
        return

    if metadata.exif:
        options["exif"] = metadata.exif
    if metadata.icc_profile:
        options["icc_profile"] = metadata.icc_profile
    if metadata.xmp:
        options["xmp"] = metadata.xmp
    if format_name == "PNG":
        pnginfo = _png_info(metadata.info)
        if pnginfo is not None:
            options["pnginfo"] = pnginfo
    elif format_name == "TIFF":
        if metadata.info.get("dpi"):
            options["dpi"] = metadata.info["dpi"]
    image.save(output_path, format=format_name, **options)


def _png_info(info: dict[str, Any]) -> PngImagePlugin.PngInfo | None:
    pnginfo = PngImagePlugin.PngInfo()
    added = False
    for key, value in info.items():
        if not isinstance(value, str) or key in {
            "icc_profile",
            "exif",
            "xmp",
            "dpi",
            "transparency",
        }:
            continue
        if key == "XML:com.adobe.xmp":
            pnginfo.add_itxt(key, value)
        else:
            pnginfo.add_text(key, value)
        added = True
    return pnginfo if added else None


def _jpeg_metadata_markers(data: bytes) -> tuple[bytes, ...]:
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("invalid JPEG file: missing start marker")
    markers = []
    position = 2
    while position < len(data):
        if data[position] != 0xFF:
            break
        start = position
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            break
        marker = data[position]
        position += 1
        if marker == 0xDA:
            break
        if marker in {0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7:
            continue
        if position + 2 > len(data):
            break
        segment_length = int.from_bytes(data[position : position + 2], "big")
        end = position + segment_length
        if segment_length < 2 or end > len(data):
            break
        if 0xE0 <= marker <= 0xEF or marker == 0xFE:
            markers.append(data[start:end])
        position = end
    return tuple(markers)


def _restore_jpeg_metadata(encoded: bytes, metadata_markers: tuple[bytes, ...]) -> bytes:
    if not encoded.startswith(b"\xff\xd8"):
        raise ValueError("JPEG encoder returned invalid data")
    stripped = bytearray(encoded[:2])
    position = 2
    while position < len(encoded):
        if encoded[position] != 0xFF:
            stripped.extend(encoded[position:])
            break
        start = position
        while position < len(encoded) and encoded[position] == 0xFF:
            position += 1
        if position >= len(encoded):
            stripped.extend(encoded[start:])
            break
        marker = encoded[position]
        position += 1
        if marker == 0xDA:
            stripped.extend(encoded[start:])
            break
        if marker in {0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7:
            stripped.extend(encoded[start:position])
            continue
        if position + 2 > len(encoded):
            stripped.extend(encoded[start:])
            break
        segment_length = int.from_bytes(encoded[position : position + 2], "big")
        end = position + segment_length
        if segment_length < 2 or end > len(encoded):
            stripped.extend(encoded[start:])
            break
        if not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            stripped.extend(encoded[start:end])
        position = end
    return bytes(stripped[:2]) + b"".join(metadata_markers) + bytes(stripped[2:])
