"""qr extract provenance sidecar (#31)."""
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
from click.testing import CliRunner

from qradiomics.cli.commands.extract import extract
from qradiomics.extractor_registry import run_multi_extraction
from qradiomics.provenance_sidecar import COLUMNS, build_sidecar, mask_geometry, source_roi_hash
from qradiomics.roi_hash import roi_hash

SPACING = (0.8, 1.2, 2.5)  # x, y, z
ORIGIN = (-10.0, 20.0, 5.0)
DIRECTION = (0, 1, 0, -1, 0, 0, 0, 0, 1)  # rotated in-plane, still orthonormal
CENTRE_IDX = (20, 18, 10)  # x, y, z
RADIUS = 5


def _img(arr):
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing(SPACING)
    im.SetOrigin(ORIGIN)
    im.SetDirection(DIRECTION)
    return im


@pytest.fixture
def case(tmp_path):
    z, y, x = np.ogrid[:24, :40, :40]
    cx, cy, cz = CENTRE_IDX
    mask = (((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) <= RADIUS**2).astype("uint8")
    ct = np.random.RandomState(0).randint(-200, 200, mask.shape).astype("int16")
    sitk.WriteImage(_img(ct), str(tmp_path / "CT.nrrd"))
    sitk.WriteImage(_img(mask), str(tmp_path / "mask.nrrd"))
    man = tmp_path / "manifest.csv"
    man.write_text(
        "patient_id,modality,image_path,mask_path\n"
        f"p1,CT,{tmp_path/'CT.nrrd'},{tmp_path/'mask.nrrd'}\n"
    )
    return tmp_path, man


def test_sphere_centre_and_size(case):
    tmp, _ = case
    g = mask_geometry(str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd"), 1)
    expected = _img(np.zeros((24, 40, 40), "uint8")).TransformContinuousIndexToPhysicalPoint(
        [float(c) for c in CENTRE_IDX]
    )
    half = max(SPACING) / 2
    assert np.allclose(g["crop_center_mm"], expected, atol=half)
    assert np.allclose(g["crop_size_mm"], [(2 * RADIUS + 1) * s for s in SPACING], atol=half)
    assert np.allclose(g["native_spacing_mm"], SPACING)


def test_resample_factors_same_source_roi_different_roi(case):
    tmp, _ = case
    a = mask_geometry(str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd"), 1, (1.0, 1.0, 1.0))
    b = mask_geometry(str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd"), 1, (2.0, 2.0, 2.0))
    assert a["source_roi"] == b["source_roi"]
    assert a["roi"] != b["roi"]
    assert a["roi"] != a["source_roi"]


def _run(man, out, *args):
    res = CliRunner().invoke(extract, ["-m", str(man), "-o", str(out), *args])
    assert res.exit_code == 0, res.output
    return pd.read_parquet(out.with_name("features.provenance.parquet"))


def test_cli_sidecar_rtools_and_csv_unchanged(case):
    tmp, man = case
    out = tmp / "o" / "features.csv"
    side = _run(man, out, "--engine", "rtools")
    assert list(side.columns) == list(COLUMNS)
    assert len(side) == 1 and side.loc[0, "patient_id"] == "p1"
    assert side.loc[0, "roi_label"] == "1"
    assert list(side.loc[0, "resample_factor"]) == [1.0, 1.0, 1.0]
    ref = tmp / "ref"
    ref.mkdir()
    run_multi_extraction(["rtools"], uuid4(), man, ref, {}, 1)
    assert out.read_bytes() == (ref / "features.csv").read_bytes()


def test_cli_resampled_pyradiomics(case):
    pytest.importorskip("radiomics")
    # build the sidecar directly with the settings the engine would receive
    tmp, man = case

    side = build_sidecar(
        pd.read_csv(man, dtype=str),
        ["p1"],
        ["pyradiomics"],
        {"resampledPixelSpacing": [1.6, 2.4, 2.5]},
    )
    r = side.iloc[0]
    assert np.allclose(r["native_spacing_mm"], SPACING)
    assert np.allclose(r["resampled_spacing_mm"], [1.6, 2.4, 2.5])
    assert np.allclose(r["resample_factor"], [0.5, 0.5, 1.0])
    assert r["bin_width"] == 25.0 and r["extractor"] == "pyradiomics"
    assert r["roi"] != r["source_roi"]


def test_source_roi_depends_on_origin_and_direction():
    m = np.zeros((2, 3, 4), "uint8")
    m[0, 1, 2] = 1
    sp, o, d = (1.0, 2.0, 3.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1)
    base = source_roi_hash(m, sp, o, d)
    assert base != source_roi_hash(m, sp, (1.0, 0.0, 0.0), d)
    assert base != source_roi_hash(m, sp, o, (-1, 0, 0, 0, 1, 0, 0, 0, 1))


def test_source_roi_golden():
    m = np.zeros((2, 3, 4), "uint8")
    m[0, 1, 2] = 1
    h = source_roi_hash(m, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1))
    assert h == "b46785bb799c55f3f1b79b78c8f7c28f"


def test_source_roi_golden_label_valued_mask():
    raw = np.zeros((2, 3, 4), "uint8")
    raw[0, 1, 2] = 2
    geo = ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1))
    h = source_roi_hash((raw == 2).astype(np.uint8), *geo)
    assert h == "b46785bb799c55f3f1b79b78c8f7c28f"
    ones = np.zeros_like(raw)
    ones[0, 1, 2] = 1
    assert h == source_roi_hash(ones, *geo)
    # qradiomics.roi_hash.roi_hash binarizes: raw {0,2} hashes like {0,1}
    assert roi_hash(raw, geo[0]) == roi_hash(ones, geo[0])


def _write(tmp, arr, name):
    sitk.WriteImage(_img(arr), str(tmp / name))
    return str(tmp / name)


def test_none_label_falls_back_to_single_value_but_explicit_label_raises(case):
    from qradiomics.provenance_sidecar import AmbiguousROIError

    tmp, _ = case
    z, y, x = np.ogrid[:24, :40, :40]
    m255 = ((x - 20) ** 2 + (y - 18) ** 2 + (z - 10) ** 2 <= 25).astype("uint8") * 255
    p255 = _write(tmp, m255, "m255.nrrd")
    g1 = mask_geometry(str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd"), 1)
    g255 = mask_geometry(str(tmp / "CT.nrrd"), p255, None)
    assert g255["label"] == 255
    assert g255["source_roi"] == g1["source_roi"]  # binarized with == 255
    # an explicit label 1 that is absent must raise, not silently pick 255
    with pytest.raises(AmbiguousROIError, match="explicit"):
        mask_geometry(str(tmp / "CT.nrrd"), p255, 1)
    # None with label 1 present uses 1
    assert mask_geometry(str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd"), None)["label"] == 1


def _two_value_mask(tmp, vals, name):
    m = np.zeros((24, 40, 40), "uint8")
    m[5:8, 5:8, 5:8] = vals[0]
    m[12:15, 12:15, 12:15] = vals[1]
    return _write(tmp, m, name)


def test_ambiguous_roi_raises_and_sidecar_keeps_other_rows(case):
    from qradiomics.provenance_sidecar import AmbiguousROIError

    tmp, man = case
    ct = str(tmp / "CT.nrrd")
    p13 = _two_value_mask(tmp, (1, 3), "m13.nrrd")
    p23 = _two_value_mask(tmp, (2, 3), "m23.nrrd")
    with pytest.raises(AmbiguousROIError, match=r"m13\.nrrd.*\[1, 3\]"):
        mask_geometry(ct, p13, 2)
    man2 = pd.DataFrame(
        {
            "patient_id": ["good", "bad"],
            "image_path": [ct] * 2,
            "mask_path": [str(tmp / "mask.nrrd"), p23],
        }
    )
    side = build_sidecar(man2, ["good", "bad"], ["rtools"], {})
    assert side.loc[0, "provenance_error"] is None and side.loc[0, "source_roi"]
    bad = side.loc[1]
    assert "m23.nrrd" in bad["provenance_error"]
    assert bad["source_roi"] is None and bad["roi"] is None
    assert bad["crop_center_mm"] is None and bad["crop_size_mm"] is None
    assert np.allclose(bad["native_spacing_mm"], SPACING)
    assert bad["roi_label"] == "1"
    # paths are known from the manifest: kept on the error row (#34)
    assert bad["image_path"] == ct and bad["mask_path"] == p23


def test_leading_zero_patient_id_survives(case):
    tmp, _ = case
    man7 = tmp / "man7.csv"
    man7.write_text(
        "patient_id,modality,image_path,mask_path\n" f"007,CT,{tmp/'CT.nrrd'},{tmp/'mask.nrrd'}\n"
    )
    out = tmp / "o7" / "features.csv"
    side = _run(man7, out, "--engine", "rtools")
    assert side.loc[0, "patient_id"] == "007"
    assert pd.read_csv(out, dtype=str).loc[0, "patient_id"] == "007"


def test_pair_mode_sidecar_has_row_per_pair(case):
    tmp, _ = case
    ct, mk = str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd")
    man = tmp / "pairs.csv"
    man.write_text(
        "patient_id,pair_id,modality,image_path,mask_path\n"
        f"c1,c1.a,CT,{ct},{mk}\n"
        f"c1,c1.b,CT,{ct},{mk}\n"
    )
    out = tmp / "op" / "features.csv"
    side = _run(man, out, "--engine", "rtools")
    assert list(side.columns)[0] == "pair_id"
    assert sorted(side["pair_id"]) == ["c1.a", "c1.b"]
    assert set(side["patient_id"]) == {"c1"}
    assert side["provenance_error"].isna().all()
    assert len(pd.read_csv(out)) == 2


def test_source_roi_golden_asymmetric_geometry():
    m = np.zeros((2, 3, 4), "uint8")
    m[0, 1, 2] = 1
    m[1, 0, 3] = 1
    h = source_roi_hash(m, (0.5, 1.5, 2.5), (-3.0, 7.0, 11.0), (0, -1, 0, 1, 0, 0, 0, 0, -1))
    assert h == "b21f5e843b6fc8a6eaec7b652c14e666"


def test_repeated_patient_id_flags_every_row_regardless_of_jobs(case):
    tmp, _ = case
    ct, mk = str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd")
    man = pd.DataFrame(
        {"patient_id": ["p", "p", "q"], "image_path": [ct] * 3, "mask_path": [mk] * 3}
    )
    side = build_sidecar(man, ["q", "p", "p"], ["rtools"], {})
    assert side.loc[0, "provenance_error"] is None and side.loc[0, "source_roi"]
    for i in (1, 2):
        assert "ambiguous: repeated patient_id; give each lesion a unique id" in (
            side.loc[i, "provenance_error"]
        )
        assert side.loc[i, "source_roi"] is None and side.loc[i, "crop_size_mm"] is None
    # fewer output rows than manifest rows (a failed lesion) is still flagged
    one = build_sidecar(man, ["p"], ["rtools"], {})
    assert one.loc[0, "provenance_error"]


def test_manifest_label_column_is_ignored(case):
    tmp, _ = case
    ct, mk = str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd")
    base = pd.DataFrame({"patient_id": ["p"], "image_path": [ct], "mask_path": [mk]})
    with_label = base.assign(label="5")
    a = build_sidecar(base, ["p"], ["rtools"], {})
    b = build_sidecar(with_label, ["p"], ["rtools"], {})
    assert a.loc[0, "source_roi"] == b.loc[0, "source_roi"] and b.loc[0, "provenance_error"] is None


def test_label_resolved_per_engine(case):
    tmp, _ = case
    ct = str(tmp / "CT.nrrd")
    p12 = _two_value_mask(tmp, (1, 2), "m12.nrrd")
    man = pd.DataFrame({"patient_id": ["p"], "image_path": [ct], "mask_path": [p12]})
    only2 = build_sidecar(man, ["p"], ["rtools"], {"rtools_label": 2})
    assert only2.loc[0, "provenance_error"] is None and only2.loc[0, "roi_label"] == "2"
    # pyradiomics label=2 vs rtools default (1): different labels -> error, no pick
    mixed = build_sidecar(man, ["p"], ["pyradiomics", "rtools"], {"label": 2})
    assert "different labels" in mixed.loc[0, "provenance_error"]
    assert mixed.loc[0, "source_roi"] is None
    # the rtools label does not leak into pyradiomics' resolution
    py_only = build_sidecar(man, ["p"], ["pyradiomics"], {"rtools_label": 2})
    assert py_only.loc[0, "roi_label"] == "1"


def test_failed_write_removes_stale_sidecar(case, monkeypatch):
    from qradiomics.cli.commands.extract import _commit_provenance

    tmp, _ = case
    out = tmp / "features.csv"
    stale = tmp / "features.provenance.parquet"
    stale.write_text("old")
    side = pd.DataFrame({"patient_id": ["p"], "provenance_error": [None]})

    def boom(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    _commit_provenance(side, out)
    assert not stale.exists()
    assert not list(tmp.glob(".features.provenance*"))


def test_only_zero_row_exit_writes_no_sidecar(case):
    tmp, _ = case
    man = tmp / "nomask.csv"
    man.write_text(f"patient_id,modality,image_path,mask_path\np1,CT,{tmp/'CT.nrrd'},\n")
    out = tmp / "oz" / "features.csv"
    res = CliRunner().invoke(
        extract, ["-m", str(man), "-o", str(out), "--engine", "rtools", "--only", "p1"]
    )
    assert res.exit_code == 1
    assert not (out.parent / "features.provenance.parquet").exists()


def test_source_roi_hash_binarizes_and_goldens_unchanged():
    raw = np.zeros((2, 3, 4), "uint8")
    raw[0, 1, 2] = 2
    ones = (raw > 0).astype("uint8")
    geo = ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1))
    assert source_roi_hash(raw, *geo) == source_roi_hash(ones, *geo)
    assert source_roi_hash(ones, *geo) == "b46785bb799c55f3f1b79b78c8f7c28f"
    m = np.zeros((2, 3, 4), "uint8")
    m[0, 1, 2] = m[1, 0, 3] = 1
    assert (
        source_roi_hash(m, (0.5, 1.5, 2.5), (-3.0, 7.0, 11.0), (0, -1, 0, 1, 0, 0, 0, 0, -1))
        == "b21f5e843b6fc8a6eaec7b652c14e666"
    )


def test_pysera_multilabel_mask_marked_unverified(case):
    tmp, _ = case
    ct = str(tmp / "CT.nrrd")
    p12 = _two_value_mask(tmp, (1, 2), "m12p.nrrd")
    man = pd.DataFrame(
        {
            "patient_id": ["multi", "single"],
            "image_path": [ct] * 2,
            "mask_path": [p12, str(tmp / "mask.nrrd")],
        }
    )
    side = build_sidecar(man, ["multi", "single"], ["pysera"], {})
    multi, single = side.loc[0], side.loc[1]
    assert multi["provenance_error"] == "roi-rule-unverified:pysera"
    assert multi["source_roi"] is None and multi["mask_path"] == p12
    assert single["provenance_error"] is None and single["source_roi"]
    # other engines keep the ==1 rule
    assert build_sidecar(man, ["multi"], ["rtools"], {}).loc[0, "provenance_error"] is None


def test_crash_between_features_replace_and_sidecar_leaves_no_stale_sidecar(case, monkeypatch):
    import importlib

    ex = importlib.import_module("qradiomics.cli.commands.extract")

    tmp, man = case
    out = tmp / "o" / "features.csv"
    args = ["-m", str(man), "-o", str(out), "--engine", "rtools"]
    assert CliRunner().invoke(extract, args).exit_code == 0
    side = out.parent / "features.provenance.parquet"
    assert side.exists()

    def boom(*a, **k):
        raise RuntimeError("crash after replace")

    monkeypatch.setattr(ex, "_commit_provenance", boom)
    res = CliRunner().invoke(extract, args)
    assert res.exit_code != 0
    assert out.exists() and not side.exists()


def test_pattern_resample_reaches_extractor_and_sidecar(case, monkeypatch):
    """#30: preprocessing.resample -> resampledPixelSpacing; explicit settings win."""
    import importlib

    ex = importlib.import_module("qradiomics.cli.commands.extract")
    from qradiomics.pattern_loader import PatternTemplate

    seen = {}
    real = ex.run_multi_extraction

    def spy(**kw):
        seen.update(kw["extraction_settings"])
        return real(**kw)

    monkeypatch.setattr(ex, "run_multi_extraction", spy)
    pytest.importorskip("radiomics")
    tmp, man = case
    tmpl = PatternTemplate.model_validate(
        {
            "pattern_id": "t",
            "name": "t",
            "preprocessing": {
                "resample": {"enabled": True, "spacing": [1, 1, 1], "interpolation": "bspline"}
            },
            "feature_extraction": {"image_types": ["Original"], "feature_classes": ["firstorder"]},
        }
    )
    monkeypatch.setattr(ex.PatternLoader, "get_pattern", lambda self, pid: tmpl)
    side = _run(man, tmp / "o" / "features.csv", "-p", "t", "--engine", "pyradiomics")
    assert seen["resampledPixelSpacing"] == [1.0, 1.0, 1.0]
    assert seen["interpolator"] == "sitkBSpline"
    assert np.allclose(side.loc[0, "resampled_spacing_mm"], [1, 1, 1])
    assert np.allclose(side.loc[0, "native_spacing_mm"], SPACING)

    tmpl.feature_extraction.settings = {"resampledPixelSpacing": [2, 2, 2]}
    seen.clear()
    _run(man, tmp / "o2" / "features.csv", "-p", "t", "--engine", "pyradiomics")
    assert seen["resampledPixelSpacing"] == [2, 2, 2]
