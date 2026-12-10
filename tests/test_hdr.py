import hashlib

import numpy as np
import pytest
from PIL import Image

from app.hdr import enhance_hdr, save_hdr_version


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_hdr_tone_mapping_preserves_dimensions_and_saves_separately(tmp_path):
    source = tmp_path / "source.png"
    output = tmp_path / "source_HDR.png"
    pixels = np.tile(np.arange(64, dtype=np.uint8), (40, 1))
    rgb = np.dstack((pixels, pixels, pixels))
    Image.fromarray(rgb).save(source)
    original_hash = _sha256(source)

    enhanced = enhance_hdr(rgb[:, :, ::-1].copy())
    saved = save_hdr_version(source, output)

    assert enhanced.shape == (40, 64, 3)
    assert not np.array_equal(enhanced, rgb[:, :, ::-1])
    assert saved == output.resolve()
    assert _sha256(source) == original_hash
    with Image.open(output) as result:
        assert result.size == (64, 40)


def test_hdr_refuses_to_overwrite_source_or_existing_output(tmp_path):
    source = tmp_path / "source.png"
    _ = Image.new("RGB", (12, 8), (30, 50, 70)).save(source)
    original_hash = _sha256(source)
    with pytest.raises(ValueError, match="overwrite"):
        save_hdr_version(source, source)

    output = tmp_path / "existing.png"
    output.write_bytes(b"keep this file")
    with pytest.raises(FileExistsError, match="already exists"):
        save_hdr_version(source, output)
    assert _sha256(source) == original_hash
    assert output.read_bytes() == b"keep this file"


def test_hdr_rejects_non_uint8_or_non_color_arrays():
    with pytest.raises(ValueError, match="BGR color"):
        enhance_hdr(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="8-bit or 16-bit"):
        enhance_hdr(np.zeros((10, 10, 3), dtype=np.float32))
