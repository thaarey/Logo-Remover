import hashlib
import json

import pytest
import cv2
import numpy as np
from PIL import Image, ImageCms, PngImagePlugin

from app.detection.ocr import DetectedText
from app.metadata.image_io import load_image, save_image
from app.pipeline import process_image


class NoTextDetector:
    def detect(self, image):
        return []


class TwoPassDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        if self.calls == 1:
            polygon = ((8, 8), (55, 8), (55, 57), (8, 57))
        else:
            polygon = ((78, 42), (132, 42), (132, 96), (78, 96))
        return [DetectedText(polygon, f"candidate-{self.calls}", 0.9)]


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pipeline_preserves_dimensions_exif_icc_and_original(tmp_path):
    source_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    source = source_dir / "source.jpg"
    output = output_dir / "output.jpg"
    debug = tmp_path / "debug"
    image = Image.new("RGB", (37, 29), (90, 120, 150))
    exif = Image.Exif()
    exif[270] = "Synthetic bicycle photograph"
    exif[274] = 6
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image.save(source, exif=exif, icc_profile=icc)
    original_hash = _sha256(source)

    report = process_image(source, output, debug, detector=NoTextDetector())

    assert _sha256(source) == original_hash
    with Image.open(output) as processed:
        assert processed.size == (37, 29)
        assert processed.getexif()[270] == "Synthetic bicycle photograph"
        assert processed.getexif()[274] == 6
        assert processed.info["icc_profile"] == icc
    assert report["image_width"] == 37
    assert report["image_height"] == 29
    assert report["processing_seconds"] >= 0
    assert json.loads((debug / "source_report.json").read_text())["detected_text"] == []
    assert report["residual_iteration_limit"] == 2
    assert report["residual_iterations"][0]["stopped"] == "no_new_detections"
    assert {
        "source_original.png",
        "source_detections.png",
        "source_mask.png",
        "source_restored.png",
        "source_comparison.png",
        "source_report.json",
    }.issubset({path.name for path in debug.iterdir()})


def test_output_cannot_overwrite_original_or_existing_file(tmp_path):
    source_dir = tmp_path / "input"
    source_dir.mkdir()
    source = source_dir / "source.png"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    existing_output = output_dir / "existing.png"
    Image.new("RGB", (8, 8)).save(source)
    Image.new("RGB", (8, 8)).save(existing_output)

    with pytest.raises(ValueError, match="overwrite"):
        process_image(source, source, tmp_path / "debug", detector=NoTextDetector())
    with pytest.raises(FileExistsError, match="already exists"):
        process_image(
            source, existing_output, tmp_path / "debug", detector=NoTextDetector()
        )


def test_pipeline_rescans_with_a_finite_configured_limit(tmp_path):
    source_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    source = source_dir / "marked.png"
    output = output_dir / "restored.png"
    image = np.full((110, 150, 3), 235, dtype=np.uint8)
    cv2.putText(image, "A", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (10, 10, 10), 4)
    cv2.putText(image, "B", (82, 91), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (10, 10, 10), 4)
    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(source)
    detector = TwoPassDetector()

    report = process_image(
        source,
        output,
        tmp_path / "debug",
        detector=detector,
        residual_iterations=1,
    )

    assert detector.calls == 2
    assert report["residual_iteration_limit"] == 1
    assert report["residual_iterations"][0]["new_detection_count"] == 1
    assert report["residual_iterations"][0]["new_mask_pixels"] > 0
    assert report["masked_pixels"] > 0


def test_pipeline_rejects_negative_residual_iteration_limit(tmp_path):
    source_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    source = source_dir / "source.png"
    Image.new("RGB", (8, 8), (90, 120, 150)).save(source)

    with pytest.raises(ValueError, match="residual_iterations"):
        process_image(
            source,
            output_dir / "output.png",
            tmp_path / "debug",
            detector=NoTextDetector(),
            residual_iterations=-1,
        )


def test_jpeg_iptc_and_xmp_markers_survive_processing(tmp_path):
    source_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    source = source_dir / "tagged.jpg"
    output = output_dir / "tagged_out.jpg"
    debug = tmp_path / "debug"
    Image.new("RGB", (16, 16), (120, 130, 140)).save(source)
    iptc_payload = b"Photoshop 3.0\x00test"
    iptc = b"\xff\xed" + (len(iptc_payload) + 2).to_bytes(2, "big") + iptc_payload
    xmp_payload = b"http://ns.adobe.com/xap/1.0/\x00<xmp>local</xmp>"
    xmp = b"\xff\xe1" + (len(xmp_payload) + 2).to_bytes(2, "big") + xmp_payload
    tagged_bytes = source.read_bytes()
    source.write_bytes(tagged_bytes[:2] + iptc + xmp + tagged_bytes[2:])
    original_hash = _sha256(source)

    process_image(source, output, debug, detector=NoTextDetector())

    result = load_image(output)
    assert _sha256(source) == original_hash
    assert iptc in result.metadata.jpeg_markers
    assert xmp in result.metadata.jpeg_markers


@pytest.mark.parametrize(
    ("image_format", "suffix"),
    [("PNG", ".png"), ("TIFF", ".tiff"), ("WEBP", ".webp")],
)
def test_non_jpeg_formats_preserve_dimensions_exif_and_icc(
    tmp_path, image_format, suffix
):
    source_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    source = source_dir / f"source{suffix}"
    output = output_dir / f"output{suffix}"
    image = Image.new("RGB", (23, 19), (100, 130, 170))
    exif = Image.Exif()
    exif[270] = "Metadata fixture"
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    save_options = {"format": image_format, "exif": exif, "icc_profile": icc}
    if image_format == "PNG":
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_itxt("XML:com.adobe.xmp", "<xmp>png fixture</xmp>")
        save_options["pnginfo"] = pnginfo
    elif image_format == "WEBP":
        save_options["xmp"] = b"<xmp>webp fixture</xmp>"
    image.save(source, **save_options)

    process_image(source, output, tmp_path / "debug", detector=NoTextDetector())

    with Image.open(output) as processed:
        assert processed.size == (23, 19)
        assert processed.getexif()[270] == "Metadata fixture"
        assert processed.info["icc_profile"] == icc
        if image_format == "PNG":
            assert processed.info["XML:com.adobe.xmp"] == "<xmp>png fixture</xmp>"
        elif image_format == "WEBP":
            assert processed.info["xmp"] == b"<xmp>webp fixture</xmp>"


def test_mpo_primary_frame_loads_as_jpeg_and_drops_invalid_mpf_index(tmp_path):
    source_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    source = source_dir / "source.jpg"
    output = output_dir / "output.jpg"
    first = Image.new("RGB", (24, 18), (120, 130, 140))
    second = Image.new("RGB", (24, 18), (80, 90, 100))
    first.save(source, format="MPO", save_all=True, append_images=[second])

    loaded = load_image(source)
    save_image(output, loaded.bgr, loaded.metadata, loaded.alpha)
    result = load_image(output)

    assert loaded.metadata.source_format == "MPO"
    assert loaded.metadata.source_frame_count == 2
    assert result.metadata.image_format == "JPEG"
    assert (result.bgr.shape[1], result.bgr.shape[0]) == (24, 18)
    assert all(marker[4:8] != b"MPF\x00" for marker in result.metadata.jpeg_markers)
