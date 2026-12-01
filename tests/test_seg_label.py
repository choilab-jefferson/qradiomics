"""seg.nrrd -> label writer: layer selection and layer OR."""
import numpy as np
import pytest

nrrd = pytest.importorskip("nrrd")
sitk = pytest.importorskip("SimpleITK")

from qradiomics.io.seg_label import read_segments, write_target_label


def _seg(tmp_path, extra=None):
    a = np.zeros((3, 6, 5, 4), dtype=np.uint8)  # list, x, y, z
    a[0, 0:2] = 1
    a[1, 3:5] = 1
    a[2] = 1  # a "PTV"-like big layer that must stay out
    hdr = {
        "kinds": ["list", "domain", "domain", "domain"],
        "space": "left-posterior-superior",
        "space directions": np.array([[np.nan] * 3, [2.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]]),
        "space origin": np.array([1.0, 2.0, 3.0]),
        "Segment0_Name": "GTV 2",
        "Segment1_Name": "GTV 3",
        "Segment2_Name": "PTV",
    }
    hdr.update(extra or {})
    p = tmp_path / "x_tv.seg.nrrd"
    nrrd.write(str(p), a, hdr)
    return p


def test_read_and_or_layers(tmp_path):
    p = _seg(tmp_path)
    assert read_segments(p) == [(0, "GTV 2"), (1, "GTV 3"), (2, "PTV")]
    out = write_target_label(p, [0, 1], tmp_path / "o.nrrd")
    img = sitk.ReadImage(str(out))
    arr = sitk.GetArrayFromImage(img)  # z, y, x
    assert arr.shape == (4, 5, 6)
    assert arr.sum() == 4 * 5 * 2 * 2  # two x-slabs of 2 columns, all y,z; PTV excluded
    assert img.GetSpacing() == (2.0, 2.0, 3.0) and img.GetOrigin() == (1.0, 2.0, 3.0)
    single = sitk.GetArrayFromImage(
        sitk.ReadImage(str(write_target_label(p, [1], tmp_path / "s.nrrd")))
    )
    assert single.sum() == 4 * 5 * 2


def test_refuses_layer_keys(tmp_path):
    p = _seg(tmp_path, {"Segment0_Layer": "0", "Segment0_LabelValue": "1"})
    with pytest.raises(ValueError, match="unsupported"):
        read_segments(p)


def test_layers_for_manifest_row_tolerates_float_and_pipes():
    from qradiomics.io.seg_label import layers_for_manifest_row

    assert layers_for_manifest_row("4.0") == [4]
    assert layers_for_manifest_row(4) == [4]
    assert layers_for_manifest_row("1|2") == [1, 2]
