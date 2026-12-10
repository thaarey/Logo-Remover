from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import rawpy
import tifffile
from PIL import Image, ImageCms, ImageOps


@dataclass(frozen=True)
class RawMetadata:
    orientation: int
    make: str | None
    model: str | None
    software: str | None
    date_time: str | None
    xmp: bytes | None
    icc_profile: bytes


@dataclass
class DecodedRawImage:
    rgb16: np.ndarray
    metadata: RawMetadata


def decode_pro_raw(path: str | Path) -> DecodedRawImage:
    source = Path(path)
    if source.suffix.lower() != ".dng":
        raise ValueError(f"RAW input must be a DNG file: {source}")

    metadata = _read_raw_metadata(source)
    with rawpy.imread(str(source)) as raw:
        rgb16 = raw.postprocess(
            output_bps=16,
            gamma=(2.4, 12.92),
            no_auto_bright=True,
            use_camera_wb=True,
            output_color=rawpy.ColorSpace.sRGB,
            user_flip=0,
        )
    if rgb16.dtype != np.uint16 or rgb16.ndim != 3 or rgb16.shape[2] != 3:
        raise ValueError("LibRaw did not return a 16-bit RGB image")
    return DecodedRawImage(np.ascontiguousarray(rgb16), metadata)


def load_photo_preview(path: str | Path) -> np.ndarray:
    source = Path(path)
    if source.suffix.lower() == ".dng":
        decoded = decode_pro_raw(source)
        rgb8 = np.right_shift(decoded.rgb16.astype(np.uint32) + 128, 8).clip(
            0, 255
        ).astype(np.uint8)
        return _rgb_to_oriented_bgr(rgb8, decoded.metadata.orientation)

    if source.suffix.lower() in {".tif", ".tiff"}:
        high_bit = _read_rgb16_tiff(source, required=False)
        if high_bit is not None:
            rgb16, metadata = high_bit
            rgb8 = np.right_shift(rgb16.astype(np.uint32) + 128, 8).clip(
                0, 255
            ).astype(np.uint8)
            return _rgb_to_oriented_bgr(rgb8, metadata.orientation)

    from app.metadata.image_io import load_image

    loaded = load_image(source)
    orientation = _read_exif_orientation(source)
    return orient_pixels(loaded.bgr, orientation)


def load_photo_thumbnail(
    path: str | Path, size: tuple[int, int] = (256, 192)
) -> np.ndarray:
    source = Path(path)
    if source.suffix.lower() == ".dng":
        metadata = _read_raw_metadata(source)
        with rawpy.imread(str(source)) as raw:
            thumbnail = raw.extract_thumb()
        if thumbnail.format == rawpy.ThumbFormat.JPEG:
            with Image.open(BytesIO(thumbnail.data)) as image:
                rgb = np.asarray(image.convert("RGB"))
        else:
            decoded = decode_pro_raw(source)
            rgb = _to_rgb8(decoded.rgb16)
        rgb = _resize_rgb(rgb, size)
        return _rgb_to_oriented_bgr(rgb, metadata.orientation)

    if source.suffix.lower() in {".tif", ".tiff"}:
        high_bit = _read_rgb16_tiff(source, required=False)
        if high_bit is not None:
            rgb16, metadata = high_bit
            rgb8 = _to_rgb8(rgb16)
            rgb = _resize_rgb(_orient_pixels(rgb8, metadata.orientation), size)
            return np.ascontiguousarray(rgb[:, :, ::-1])

    with Image.open(source) as image:
        preview = ImageOps.exif_transpose(image).convert("RGB")
        preview.thumbnail(size, Image.Resampling.LANCZOS)
        rgb = np.asarray(preview)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def load_rgb16_tiff(
    path: str | Path, required: bool = True
) -> tuple[np.ndarray, RawMetadata] | None:
    return _read_rgb16_tiff(Path(path), required)


def save_rgb16_tiff(
    destination_path: str | Path,
    rgb16: np.ndarray,
    metadata: RawMetadata,
    source_path: str | Path | None = None,
) -> Path:
    destination = Path(destination_path).resolve()
    if rgb16.dtype != np.uint16 or rgb16.ndim != 3 or rgb16.shape[2] != 3:
        raise ValueError("16-bit TIFF output requires an RGB uint16 image")
    if destination.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("16-bit RAW output must use a .tif or .tiff extension")
    if source_path is not None and destination == Path(source_path).resolve():
        raise ValueError("output must not overwrite the source photograph")
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{uuid.uuid4().hex}.tmp{destination.suffix}"
    )
    try:
        extra_tags = [(274, "H", 1, metadata.orientation, False)]
        if metadata.make:
            extra_tags.append((271, "s", 0, metadata.make, False))
        if metadata.model:
            extra_tags.append((272, "s", 0, metadata.model, False))
        if metadata.xmp:
            extra_tags.append((700, "B", len(metadata.xmp), metadata.xmp, False))
        tifffile.imwrite(
            temporary,
            np.ascontiguousarray(rgb16),
            photometric="rgb",
            planarconfig="contig",
            bitspersample=16,
            software=metadata.software,
            datetime=metadata.date_time,
            iccprofile=metadata.icc_profile,
            extratags=extra_tags,
            metadata=None,
        )
        os.link(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def apply_restoration_delta(
    source_rgb16: np.ndarray,
    working_rgb8: np.ndarray,
    restored_rgb8: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    if source_rgb16.dtype != np.uint16 or source_rgb16.ndim != 3 or source_rgb16.shape[2] != 3:
        raise ValueError("source_rgb16 must be a 16-bit RGB image")
    if working_rgb8.dtype != np.uint8 or restored_rgb8.dtype != np.uint8:
        raise ValueError("working and restored images must use 8-bit channels")
    if working_rgb8.shape != source_rgb16.shape or restored_rgb8.shape != source_rgb16.shape:
        raise ValueError("working and restored image dimensions must match the RAW source")
    if mask.shape != source_rgb16.shape[:2]:
        raise ValueError("restoration mask dimensions must match the RAW source")

    result = source_rgb16.copy()
    selected = mask > 0
    if not np.any(selected):
        return result
    delta = (
        restored_rgb8.astype(np.int32) - working_rgb8.astype(np.int32)
    ) * 257
    result[selected] = np.clip(
        source_rgb16[selected].astype(np.int32) + delta[selected], 0, 65535
    ).astype(np.uint16)
    return result


def orient_pixels(image: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 1:
        oriented = image
    elif orientation == 2:
        oriented = np.flip(image, axis=1)
    elif orientation == 3:
        oriented = np.rot90(image, 2)
    elif orientation == 4:
        oriented = np.flip(image, axis=0)
    elif orientation == 5:
        oriented = np.swapaxes(image, 0, 1)
    elif orientation == 6:
        oriented = np.rot90(image, 3)
    elif orientation == 7:
        oriented = np.flip(np.swapaxes(image, 0, 1), axis=(0, 1))
    elif orientation == 8:
        oriented = np.rot90(image, 1)
    else:
        raise ValueError(f"unsupported EXIF orientation: {orientation}")
    return np.ascontiguousarray(oriented)


def _read_raw_metadata(path: Path) -> RawMetadata:
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        tags = page.tags
        orientation_tag = tags.get("Orientation")
        orientation = int(orientation_tag.value) if orientation_tag else 1
        xmp = None
        for candidate in _walk_ifds(page):
            xmp_tag = candidate.tags.get("XMP")
            if xmp_tag is not None:
                value = xmp_tag.value
                xmp = value if isinstance(value, bytes) else str(value).encode("utf-8")
                break
        return RawMetadata(
            orientation=orientation,
            make=_tag_text(tags.get("Make")),
            model=_tag_text(tags.get("Model")),
            software=_tag_text(tags.get("Software")),
            date_time=_tag_text(tags.get("DateTime")),
            xmp=xmp,
            icc_profile=_srgb_profile(),
        )


def _walk_ifds(page):
    yield page
    subpages = page.pages
    if subpages:
        for subpage in subpages:
            yield from _walk_ifds(subpage)


def _tag_text(tag) -> str | None:
    if tag is None:
        return None
    value = tag.value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").rstrip("\x00")
    if isinstance(value, str):
        return value
    return str(value)


def _read_rgb16_tiff(
    path: Path, required: bool
) -> tuple[np.ndarray, RawMetadata] | None:
    with tifffile.TiffFile(path) as tiff:
        if not tiff.pages:
            if required:
                raise ValueError(f"TIFF has no image pages: {path}")
            return None
        page = tiff.pages[0]
        if page.dtype != np.dtype(np.uint16) or page.samplesperpixel != 3:
            if required:
                raise ValueError(f"TIFF is not a 16-bit RGB image: {path}")
            return None
        rgb16 = page.asarray()
        if rgb16.ndim != 3 or rgb16.shape[2] != 3:
            if required:
                raise ValueError(f"TIFF has an unsupported channel layout: {path}")
            return None

        tags = page.tags
        orientation_tag = tags.get("Orientation")
        xmp_tag = tags.get("XMP")
        icc_tag = tags.get("InterColorProfile")
        xmp_value = xmp_tag.value if xmp_tag else None
        xmp = (
            xmp_value
            if isinstance(xmp_value, bytes) or xmp_value is None
            else str(xmp_value).encode("utf-8")
        )
        metadata = RawMetadata(
            orientation=int(orientation_tag.value) if orientation_tag else 1,
            make=_tag_text(tags.get("Make")),
            model=_tag_text(tags.get("Model")),
            software=_tag_text(tags.get("Software")),
            date_time=_tag_text(tags.get("DateTime")),
            xmp=xmp,
            icc_profile=icc_tag.value if icc_tag else _srgb_profile(),
        )
    return np.ascontiguousarray(rgb16), metadata


def _read_exif_orientation(path: Path) -> int:
    with Image.open(path) as image:
        return int(image.getexif().get(274, 1))


def _rgb_to_oriented_bgr(rgb: np.ndarray, orientation: int) -> np.ndarray:
    import cv2

    return cv2.cvtColor(orient_pixels(rgb, orientation), cv2.COLOR_RGB2BGR)


def _to_rgb8(rgb16: np.ndarray) -> np.ndarray:
    return np.right_shift(rgb16.astype(np.uint32) + 128, 8).clip(0, 255).astype(
        np.uint8
    )


def _resize_rgb(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    preview = Image.fromarray(rgb, mode="RGB")
    preview.thumbnail(size, Image.Resampling.LANCZOS)
    return np.asarray(preview)


@lru_cache(maxsize=1)
def _srgb_profile() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
