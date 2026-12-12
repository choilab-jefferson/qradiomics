"""qr extract --resample for every engine; qr preprocess writes compressed NRRD (#36)."""
import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
from click.testing import CliRunner

from qradiomics.cli.commands.extract import extract
from qradiomics.extractor import pyradiomics_available

SPACING = (0.8, 0.8, 2.5)


@pytest.fixture
def case(tmp_path):
    z, y, x = np.ogrid[:20, :40, :40]
    mask = (((x - 20) ** 2 + (y - 20) ** 2 + ((z - 10) * 3) ** 2) <= 81).astype("uint8")
    ct = np.random.RandomState(0).randint(-200, 200, mask.shape).astype("int16")
    for name, arr in (("CT", ct), ("mask", mask)):
        im = sitk.GetImageFromArray(arr)
        im.SetSpacing(SPACING)
        sitk.WriteImage(im, str(tmp_path / f"{name}.nrrd"), True)
    man = tmp_path / "manifest.csv"
    man.write_text(
        "patient_id,modality,image_path,mask_path\n"
        f"p1,CT,{tmp_path/'CT.nrrd'},{tmp_path/'mask.nrrd'}\n"
    )
    return tmp_path, man


def _run(tmp, man, name, *args):
    from qradiomics.provenance_sidecar import sidecar_path

    (tmp / name).mkdir()
    out = tmp / name / "features.csv"
    r = CliRunner().invoke(extract, ["-m", str(man), "-o", str(out), *args])
    assert r.exit_code == 0, r.output
    return pd.read_csv(out), pd.read_parquet(sidecar_path(out))


def _num(df):
    return df.drop(columns=["patient_id"]).select_dtypes("number")


def test_rtools_resample_opt_in(case):
    tmp, man = case
    native, s0 = _run(tmp, man, "native", "--engine", "rtools")
    res, s1 = _run(tmp, man, "res", "--engine", "rtools", "--resample", "1")
    assert list(s0["resampled_spacing_mm"][0]) == pytest.approx(list(SPACING))
    assert list(s1["resampled_spacing_mm"][0]) == pytest.approx([1, 1, 1])
    assert not np.allclose(_num(native).values, _num(res).values, equal_nan=True)
    assert not list(tmp.glob("**/_resampled"))


def test_resample_zero_is_native(case):
    tmp, man = case
    a, _ = _run(tmp, man, "a", "--engine", "rtools")
    b, _ = _run(tmp, man, "b", "--engine", "rtools", "--resample", "0")
    pd.testing.assert_frame_equal(a, b)


def test_pattern_does_not_resample_rtools(case):
    tmp, man = case
    a, s = _run(tmp, man, "a", "--engine", "rtools")
    b, s2 = _run(tmp, man, "b", "--engine", "rtools", "-p", "nsclc-survival")
    assert list(s2["resampled_spacing_mm"][0]) == pytest.approx(list(SPACING))
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.skipif(not pyradiomics_available(), reason="pyradiomics missing")
def test_pyradiomics_flag_equals_pattern_path(case):
    tmp, man = case
    a, sa = _run(tmp, man, "a", "--engine", "pyradiomics", "-p", "nsclc-survival")
    b, sb = _run(
        tmp, man, "b", "--engine", "pyradiomics", "-p", "nsclc-survival", "--resample", "1"
    )
    pd.testing.assert_frame_equal(a, b)
    assert list(sb["resampled_spacing_mm"][0]) == pytest.approx([1, 1, 1])


@pytest.mark.skipif(not pyradiomics_available(), reason="pyradiomics missing")
def test_multi_engine_sidecar(case):
    tmp, man = case
    df, s = _run(tmp, man, "m", "--engine", "rtools,pyradiomics", "--resample", "1")
    assert list(s["resampled_spacing_mm"][0]) == pytest.approx([1, 1, 1])


def test_pysera_resample(case):
    pytest.importorskip("pysera")
    tmp, man = case
    n, _ = _run(tmp, man, "n", "--engine", "pysera")
    r, s = _run(tmp, man, "r", "--engine", "pysera", "--resample", "1")
    assert list(s["resampled_spacing_mm"][0]) == pytest.approx([1, 1, 1])
    assert not np.allclose(_num(n).values, _num(r).values, equal_nan=True)


def test_preprocess_writes_gzip_nrrd(case):
    from qradiomics.cli.commands.preprocess import _crop_one

    tmp, _ = case
    out = tmp / "out"
    pid, ct, msk, err = _crop_one(
        ("p1", str(tmp / "CT.nrrd"), str(tmp / "mask.nrrd"), str(out), "roi", 5.0, 1.0)
    )
    assert err is None, err
    for f in (ct, msk):
        head = open(f, "rb").read(600)
        assert b"encoding: gzip" in head
