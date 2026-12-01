"""Tests for `qr convert rtstruct` error handling.

Reproduces the real TCIA LUNG1-035 case, where the reference CT series is
not GDCM-readable: rt-utils raises a bare Exception deep inside
`RTStructBuilder.create_from`. The command must turn that into a clean,
non-zero exit rather than dumping a traceback in the middle of a
cohort-conversion loop.
"""

import pytest
from click.testing import CliRunner

pytest.importorskip("rt_utils")

from qradiomics.cli.commands.convert import convert


def test_rtstruct_unreadable_ct_fails_cleanly(tmp_path, monkeypatch):
    # Empty CT directory (no DICOM) + a stub RTSTRUCT file.
    ct_dir = tmp_path / "ct"
    ct_dir.mkdir()
    rt_file = tmp_path / "rs.dcm"
    rt_file.write_text("not-a-real-dicom")

    # Skip the real preamble fixer — the RTSTRUCT here is a stub.
    monkeypatch.setattr("qradiomics.io.dicom.fix_dicom_preamble", lambda *a, **k: True)

    result = CliRunner().invoke(
        convert,
        [
            "rtstruct",
            "-d",
            str(ct_dir),
            "-r",
            str(rt_file),
            "--roi",
            "GTV-1",
            "-o",
            str(tmp_path / "out.nrrd"),
        ],
    )

    assert result.exit_code == 1
    assert "Could not build RTSTRUCT" in result.output
    # A clean SystemExit, not an unhandled traceback.
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_resolve_roi_priority_and_ptv_refused():
    from qradiomics.cli.commands.convert import _resolve_roi

    names = ["PTV", "ITV", "CTV"]
    assert _resolve_roi(names, candidates=["GTV", "ITV", "CTV"]) == ("ITV", "candidate-tier")
    with pytest.raises(ValueError, match="PTV"):
        _resolve_roi(names, roi="PTV")
    with pytest.raises(ValueError, match="PTV"):
        _resolve_roi(names, candidates=["GTV", "ptv"])
    with pytest.raises(ValueError, match="PTV"):
        _resolve_roi(["PTV", "GTV"])  # default-first lands on a PTV
    with pytest.raises(ValueError):
        _resolve_roi(["PTV"], candidates=["GTV", "ITV", "CTV"])


def test_resolve_roi_tier_list_uses_selector():
    from qradiomics.cli.commands.convert import _resolve_roi

    assert _resolve_roi(["PTV", "GTV_Lung", "ITV"], candidates=["GTV", "ITV", "CTV"]) == (
        "GTV_Lung",
        "candidate-tier",
    )
    assert _resolve_roi(["PTV", "MIP GTV", "CTV"], candidates=["GTV", "ITV", "CTV"])[0] == "MIP GTV"
    assert _resolve_roi(["MIP GTV", "ITV"], candidates=["GTV", "ITV", "CTV"])[0] == "ITV"
    assert _resolve_roi(["GTV 3", "GTV 2", "ITV"], candidates=["GTV", "ITV", "CTV"])[0] == "GTV 2"
    assert _resolve_roi(["Lung - CTV", "CTV"], candidates=["GTV", "ITV", "CTV"])[0] == "CTV"
    with pytest.raises(ValueError):
        _resolve_roi(["PTV", "Total Lung -GTV"], candidates=["GTV", "ITV", "CTV"])


def test_resolve_roi_mip_vs_itv_uses_volume_and_no_status_string():
    from qradiomics.cli.commands.convert import _resolve_roi

    names = ["CTV", "ITV", "GTV_MIP(2)"]
    vols = {"ITV": 100, "GTV_MIP(2)": 40}
    assert _resolve_roi(names, candidates=["GTV", "ITV", "CTV"], volume=vols.get)[0] == "GTV_MIP(2)"
    vols = {"ITV": 30, "GTV_MIP(2)": 40}
    assert _resolve_roi(names, candidates=["GTV", "ITV", "CTV"], volume=vols.get)[0] == "ITV"
    out = _resolve_roi(["gtv4 - exp", "gtv5 - exp2", "ITV"], candidates=["GTV", "ITV", "CTV"])[0]
    assert out == "gtv4 - exp" and ":" not in out
    out = _resolve_roi(["GTVexp", "exp_gtv", "ITV"], candidates=["GTV", "ITV", "CTV"])[0]
    assert out == "ITV"
