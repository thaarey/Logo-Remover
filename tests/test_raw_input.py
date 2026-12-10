import hashlib
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from app.hdr import enhance_hdr, save_hdr_version
from app.raw_input import (
    DecodedRawImage,
    RawMetadata,
    apply_restoration_delta,
    decode_pro_raw,
    load_photo_preview,
    load_photo_thumbnail,
    load_rgb16_tiff,
    orient_pixels,
)
from app.raw_pipeline import process_raw_image


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metadata(orientation=1):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return RawMetadata(
        orientation=orientation,
        make="Apple",
        model="iPhone ProRAW test",
        software="Camera",
        date_time="2026:12:10 09:00:00",
        xmp=b"<xmp>preserved</xmp>",
        icc_profile=profile,
    )


def test_actual_apple_proraw_decodes_to_oriented_16bit():
    sample = Path(__file__).resolve().parents[1] / "input" / "IMG_7814.DNG"
    if not sample.is_file():
        pytest.skip("local Apple ProRAW validation sample is not present")
    original_hash = _sha256(sample)

    decoded = decode_pro_raw(sample)
    with tifffile.TiffFile(sample) as source:
        page = source.pages[0]
        expected_shape = (page.imagelength, page.imagewidth, 3)

    assert decoded.rgb16.shape == expected_shape
    assert decoded.rgb16.dtype == np.uint16
    assert decoded.metadata.orientation == 6
    assert decoded.metadata.make == "Apple"
    assert "iPhone" in decoded.metadata.model
    assert np.unique(decoded.rgb16 & 0xFF).size > 1
    assert _sha256(sample) == original_hash
    del decoded

    preview = load_photo_preview(sample)
    assert preview.shape == (expected_shape[1], expected_shape[0], 3)
    del preview
    thumbnail = load_photo_thumbnail(sample)
    assert thumbnail.ndim == 3 and thumbnail.shape[2] == 3


def test_16bit_tone_mapping_keeps_depth_and_dimensions():
    levels = np.linspace(0, 65535, 96, dtype=np.uint16)
    rgb16 = np.tile(levels, (64, 1))
    bgr16 = np.dstack((rgb16, rgb16, rgb16))

    enhanced = enhance_hdr(bgr16)

    assert enhanced.dtype == np.uint16
    assert enhanced.shape == bgr16.shape
    assert np.any(enhanced != bgr16)


def test_raw_restoration_delta_preserves_unmasked_16bit_pixels():
    source = np.full((3, 4, 3), 257 * 120 + 91, dtype=np.uint16)
    working = np.full((3, 4, 3), 120, dtype=np.uint8)
    restored = working.copy()
    restored[1, 2] = 121
    mask = np.zeros((3, 4), dtype=np.uint8)
    mask[1, 2] = 255

    result = apply_restoration_delta(source, working, restored, mask)

    assert np.array_equal(result[mask == 0], source[mask == 0])
    assert np.all(result[1, 2] == source[1, 2] + 257)


def test_orientation_transform_rotates_dimensions_correctly():
    image = np.zeros((2, 3, 3), dtype=np.uint8)

    assert orient_pixels(image, 6).shape == (3, 2, 3)
    assert orient_pixels(image, 8).shape == (3, 2, 3)
    with pytest.raises(ValueError, match="orientation"):
        orient_pixels(image, 9)


def test_jpeg_preview_applies_exif_orientation_without_changing_source(tmp_path):
    source = tmp_path / "portrait.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (18, 12), (90, 120, 150)).save(source, exif=exif)
    original_hash = _sha256(source)

    preview = load_photo_preview(source)

    assert preview.shape == (18, 12, 3)
    assert _sha256(source) == original_hash


def test_raw_pipeline_exports_16bit_tiff_without_touching_source(
    tmp_path, monkeypatch
):
    import cv2
    import app.raw_pipeline as raw_pipeline

    source_dir = tmp_path / "input"
    source_dir.mkdir()
    source = source_dir / "sample.DNG"
    source.write_bytes(b"synthetic DNG adapter fixture")
    original_hash = _sha256(source)
    output_dir = tmp_path / "results"
    output = output_dir / "sample.tiff"
    source_rgb16 = np.full((5, 7, 3), 257 * 90 + 11, dtype=np.uint16)
    metadata = _metadata(orientation=6)
    monkeypatch.setattr(
        raw_pipeline,
        "decode_pro_raw",
        lambda path: DecodedRawImage(source_rgb16.copy(), metadata),
    )

    def engine_fn(proxy_input, proxy_output, debug_dir, **kwargs):
        assert proxy_input.suffix == ".png"
        with Image.open(proxy_input) as image:
            working_rgb = np.asarray(image).copy()
        restored_rgb = working_rgb.copy()
        restored_rgb[2, 3] = np.minimum(restored_rgb[2, 3] + 1, 255)
        Image.fromarray(restored_rgb).save(proxy_output)
        mask = np.zeros(working_rgb.shape[:2], dtype=np.uint8)
        mask[2, 3] = 255
        mask_path = Path(debug_dir) / f"{proxy_input.stem}_mask.png"
        assert cv2.imwrite(str(mask_path), mask)
        return {"masked_pixels": 1}

    report = process_raw_image(
        source,
        output,
        tmp_path / "debug",
        engine_fn=engine_fn,
    )
    saved, saved_metadata = load_rgb16_tiff(output)

    assert saved.dtype == np.uint16
    assert saved.shape == source_rgb16.shape
    assert np.array_equal(saved[0, 0], source_rgb16[0, 0])
    assert np.all(saved[2, 3] == source_rgb16[2, 3] + 257)
    assert saved_metadata.orientation == 6
    assert saved_metadata.make == "Apple"
    assert saved_metadata.model == "iPhone ProRAW test"
    assert saved_metadata.xmp == metadata.xmp
    assert load_photo_preview(output).shape == (7, 5, 3)
    assert report["decoded_bit_depth"] == 16
    assert report["processing_working_bit_depth"] == 8
    assert report["output"] == str(output.resolve())
    assert _sha256(source) == original_hash


def test_16bit_tiff_hdr_export_retains_bit_depth_and_metadata(tmp_path):
    source = tmp_path / "source.tiff"
    output = tmp_path / "source_HDR.tiff"
    rgb16 = np.tile(
        np.linspace(0, 65535, 32, dtype=np.uint16), (24, 1)
    )
    rgb16 = np.dstack((rgb16, rgb16, rgb16))
    from app.raw_input import save_rgb16_tiff

    save_rgb16_tiff(source, rgb16, _metadata(orientation=6))
    original_hash = _sha256(source)

    save_hdr_version(source, output)
    enhanced, metadata = load_rgb16_tiff(output)

    assert enhanced.dtype == np.uint16
    assert enhanced.shape == rgb16.shape
    assert np.any(enhanced != rgb16)
    assert metadata.orientation == 6
    assert metadata.make == "Apple"
    assert metadata.xmp == b"<xmp>preserved</xmp>"
    assert _sha256(source) == original_hash
