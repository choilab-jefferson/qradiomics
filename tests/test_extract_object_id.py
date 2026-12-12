"""Opt-in ``object_id`` row key for ``qr extract`` (#32)."""
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
from click.testing import CliRunner

from qradiomics.cli.commands.extract import extract
from qradiomics.extractor_registry import run_multi_extraction
from qradiomics.provenance_sidecar import COLUMNS, build_sidecar

GOLDEN = Path(__file__).parent / "golden" / "object_id"
SHAPE = (24, 40, 40)
CENTRES = {"L1": (12, 12, 8), "L2": (28, 14, 12), "L3": (20, 28, 16)}  # x, y, z
RADII = {"L1": 4, "L2": 5, "L3": 3}


def _write(arr, path):
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing((1.0, 1.0, 2.0))
    sitk.WriteImage(im, str(path), True)
    return str(path)


def _sphere(name):
    z, y, x = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
    cx, cy, cz = CENTRES[name]
    return (((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) <= RADII[name] ** 2).astype("uint8")


def build_fixture(tmp, keyed=True):
    """One CT, three lesion masks (L1-L3) of patient p1 plus a missing-mask lesion
    L4 (a failing case) and a second patient p2 whose lesion is also called L1.

    Without ``keyed`` the manifest has no object_id column and p1 repeats
    (the pre-#32 behaviour)."""
    tmp = Path(tmp)
    ct = _write(np.random.RandomState(0).randint(-200, 200, SHAPE).astype("int16"), tmp / "ct.nrrd")
    masks = {n: _write(_sphere(n), tmp / f"m_{n}.nrrd") for n in CENTRES}
    rows = [
        ("p1", "L1", masks["L1"]),
        ("p1", "L2", masks["L2"]),
        ("p1", "L3", masks["L3"]),
        ("p1", "L4", str(tmp / "missing.nrrd")),
        ("p2", "L1", masks["L2"]),
    ]
    df = pd.DataFrame(rows, columns=["patient_id", "object_id", "mask_path"])
    df.insert(1, "modality", "CT")
    df.insert(3, "image_path", ct)
    if not keyed:
        df = df.drop(columns="object_id")
        df = df[df["mask_path"] != str(tmp / "missing.nrrd")]
    man = tmp / "manifest.csv"
    df.to_csv(man, index=False)
    return man


def _extract(man, out, *args):
    res = CliRunner().invoke(extract, ["-m", str(man), "-o", str(out), *args])
    assert res.exit_code == 0, res.output
    return res


def _sidecar(out):
    return pd.read_parquet(Path(out).with_name("features.provenance.parquet"))


@pytest.mark.parametrize("engine", ["rtools", "pyradiomics"])
def test_multi_lesion_jobs4_with_failing_case(tmp_path, engine):
    if engine == "pyradiomics":
        pytest.importorskip("radiomics")
    man = build_fixture(tmp_path)
    out = tmp_path / "o" / "features.csv"
    _extract(man, out, "--engine", engine, "--jobs", "4")
    feats = pd.read_csv(out, dtype=str)
    assert list(feats.columns[:2]) == ["patient_id", "object_id"]
    keys = set(zip(feats["patient_id"], feats["object_id"]))
    assert keys == {("p1", "L1"), ("p1", "L2"), ("p1", "L3"), ("p2", "L1")}
    assert len(feats) == 4  # failed ("p1", "L4") dropped by key
    side = _sidecar(out)
    assert list(side.columns[:2]) == ["patient_id", "object_id"]
    assert set(side.columns) == set(COLUMNS) | {"object_id"}
    assert side["provenance_error"].isna().all()
    assert set(zip(side["patient_id"], side["object_id"])) == keys
    # the sidecar rows follow the feature rows one to one
    assert list(zip(side["patient_id"], side["object_id"])) == list(
        zip(feats["patient_id"], feats["object_id"])
    )
    # distinct masks give distinct source_roi; same mask on another patient matches
    by = {(r.patient_id, r.object_id): r for r in side.itertuples()}
    assert len({by[("p1", o)].source_roi for o in ("L1", "L2", "L3")}) == 3
    assert by[("p2", "L1")].source_roi == by[("p1", "L2")].source_roi
    # features belong to the right object: the L2 mask on p2 equals p1's L2 features
    f = feats.set_index(["patient_id", "object_id"]).apply(pd.to_numeric, errors="coerce")
    f = f.dropna(axis=1)
    assert np.allclose(f.loc[("p2", "L1")], f.loc[("p1", "L2")])
    assert not np.allclose(f.loc[("p1", "L1")], f.loc[("p1", "L2")])


def test_multi_engine_merge_n_rows(tmp_path):
    pytest.importorskip("radiomics")
    man = build_fixture(tmp_path)
    out = tmp_path / "o" / "features.csv"
    _extract(man, out, "--engine", "rtools,pyradiomics", "--jobs", "4")
    feats = pd.read_csv(out, dtype=str)
    assert len(feats) == 4  # n rows, not n x m
    assert not feats.duplicated(["patient_id", "object_id"]).any()
    assert any(c.startswith("rtools_") for c in feats.columns)
    assert any(c.startswith("pyradiomics_") for c in feats.columns)
    assert len(_sidecar(out)) == 4
    # registry level: result counts keys, and the merge key is not prefixed
    job = tmp_path / "job"
    job.mkdir()
    res = run_multi_extraction(["rtools", "pyradiomics"], uuid4(), man, job, {}, 2)
    assert res["patients_processed"] == 4
    merged = pd.read_csv(job / "features.csv", dtype=str)
    assert "rtools_object_id" not in merged.columns


def test_duplicate_key_gives_provenance_error(tmp_path):
    man = build_fixture(tmp_path)
    df = pd.read_csv(man, dtype=str)
    df.loc[df["object_id"] == "L3", "object_id"] = "L1"  # duplicate (p1, L1)
    df.to_csv(man, index=False)
    out = tmp_path / "o" / "features.csv"
    res = _extract(man, out, "--engine", "rtools")
    side = _sidecar(out)
    bad = side[(side["patient_id"] == "p1") & (side["object_id"] == "L1")]
    assert len(bad) == 2 and bad["provenance_error"].notna().all()
    assert (
        side[side["patient_id"].eq("p1") & side["object_id"].eq("L2")]["provenance_error"]
        .isna()
        .all()
    )
    assert "2 case(s) have no provenance" in res.output


def test_build_sidecar_unit_keyed_vs_unkeyed(tmp_path):
    man = pd.read_csv(build_fixture(tmp_path), dtype=str)
    side = build_sidecar(man, ["p1", "p1"], ["rtools"], {}, object_ids=["L1", "L2"])
    assert side["provenance_error"].isna().all()
    unkeyed = build_sidecar(man, ["p1", "p1"], ["rtools"], {})
    assert list(unkeyed.columns) == list(COLUMNS)
    assert unkeyed["provenance_error"].str.contains("repeated patient_id").all()
    with pytest.raises(ValueError):
        build_sidecar(man.drop(columns="object_id"), ["p1"], ["rtools"], {}, object_ids=["L1"])


def test_pair_mode_with_object_id(tmp_path):
    man = build_fixture(tmp_path)
    df = pd.read_csv(man, dtype=str)
    df = df[df["object_id"] != "L4"].reset_index(drop=True)
    df.insert(0, "pair_id", [f"pair{i}" for i in range(len(df))])
    df.to_csv(man, index=False)
    out = tmp_path / "o" / "features.csv"
    _extract(man, out, "--engine", "rtools", "--jobs", "4")
    feats = pd.read_csv(out, dtype=str)
    assert list(feats.columns[:3]) == ["pair_id", "patient_id", "object_id"]
    assert sorted(zip(feats["pair_id"], feats["patient_id"], feats["object_id"])) == sorted(
        zip(df["pair_id"], df["patient_id"], df["object_id"])
    )
    side = _sidecar(out)
    assert list(side.columns[:3]) == ["pair_id", "patient_id", "object_id"]
    assert side["provenance_error"].isna().all()
    assert sorted(zip(side["pair_id"], side["patient_id"], side["object_id"])) == sorted(
        zip(df["pair_id"], df["patient_id"], df["object_id"])
    )


def test_object_id_read_as_str(tmp_path):
    man = build_fixture(tmp_path)
    df = pd.read_csv(man, dtype=str)
    df["object_id"] = df["object_id"].map({"L1": "007", "L2": "1", "L3": "01", "L4": "9"})
    df.to_csv(man, index=False)
    out = tmp_path / "o" / "features.csv"
    _extract(man, out, "--engine", "rtools")
    feats = pd.read_csv(out, dtype=str)
    assert set(feats["object_id"]) == {"007", "1", "01"}
    assert set(_sidecar(out)["object_id"]) == {"007", "1", "01"}


# -- no object_id column: output identical to the pre-#32 behaviour -----------
# Golden files were generated by the origin/dev code (before this feature) on
# build_fixture(keyed=False); see tests/golden/object_id/README.md.


def test_no_object_id_column_matches_golden(tmp_path):
    man = build_fixture(tmp_path, keyed=False)
    out = tmp_path / "o" / "features.csv"
    _extract(man, out, "--engine", "rtools")
    assert out.read_bytes() == (GOLDEN / "features.csv").read_bytes()
    side = _sidecar(out)
    gold = pd.read_parquet(GOLDEN / "features.provenance.parquet")
    assert list(side.columns) == list(gold.columns) == list(COLUMNS)
    drop = ["image_path", "mask_path", "extractor_version"]
    pd.testing.assert_frame_equal(side.drop(columns=drop), gold.drop(columns=drop))
    # repeated p1 still gets provenance_error on every row; p2 is fine
    assert side.loc[side["patient_id"] == "p1", "provenance_error"].notna().all()
    assert side.loc[side["patient_id"] == "p2", "provenance_error"].isna().all()


def test_colliding_and_slash_ids_jobs2(tmp_path):
    """("a_b","c") vs ("a","b_c") must not share a temp file; "/" in an id is safe."""
    man = build_fixture(tmp_path)
    df = pd.read_csv(man, dtype=str)
    df = df[df["object_id"] != "L4"].reset_index(drop=True).iloc[:4]
    df["patient_id"] = ["a_b", "a", "x", "x"]
    df["object_id"] = ["c", "b_c", "l/1", "l2"]
    df["mask_path"] = [
        str(tmp_path / f"m_{n}.nrrd") for n in ("L1", "L2", "L3", "L1")
    ]  # distinct masks for the colliding pair
    df.to_csv(man, index=False)
    out = tmp_path / "o" / "features.csv"
    _extract(man, out, "--engine", "rtools", "--jobs", "2")
    feats = pd.read_csv(out, dtype=str).set_index(["patient_id", "object_id"])
    assert set(feats.index) == {("a_b", "c"), ("a", "b_c"), ("x", "l/1"), ("x", "l2")}
    num = feats.apply(pd.to_numeric, errors="coerce").dropna(axis=1)
    assert not np.allclose(num.loc[("a_b", "c")], num.loc[("a", "b_c")])
    assert np.allclose(num.loc[("a_b", "c")], num.loc[("x", "l2")])  # both L1 mask
    assert _sidecar(out)["provenance_error"].isna().all()


def test_all_engines_fail_keyed_gives_empty_sidecar(tmp_path):
    pytest.importorskip("radiomics")
    man = build_fixture(tmp_path)
    df = pd.read_csv(man, dtype=str)
    df["mask_path"] = str(tmp_path / "missing.nrrd")
    df.to_csv(man, index=False)
    out = tmp_path / "o" / "features.csv"
    # two engines: the registry writes a bare "patient_id" header when all fail
    _extract(man, out, "--engine", "rtools,pyradiomics")
    assert out.read_text().strip() == "patient_id"
    side = _sidecar(out)
    assert len(side) == 0 and list(side.columns[:2]) == ["patient_id", "object_id"]
