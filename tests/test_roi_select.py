"""Target-ROI selection: GTV -> ITV -> CTV, PTV never, no volume comparison."""
import pytest

from qradiomics.io.roi_select import contour_name, exhale_ambiguous, phase_path, select_target_roi


@pytest.mark.parametrize(
    "names,expected",
    [
        (["PTV", "GTV", "ITV"], ("GTV", "gtv")),
        (["gtv", "CTV"], ("gtv", "gtv")),
        (["GTV_Node", "GTV_Lung", "CTV1_Lung", "PTV"], ("GTV_Lung", "gtv_variant")),
        (["GTV-PRIMARY-CT"], ("GTV-PRIMARY-CT", "gtv_variant")),
        (["CTV", "GTVnodes", "GTVtumour", "ITV", "PTV"], ("GTVtumour", "gtv_variant")),
        (["CTV", "ITV", "PTV"], ("ITV", "itv")),
        (["PTV", "CTV"], ("CTV", "ctv")),
        (["total lung - ITV", "ITV"], ("ITV", "itv")),
        (["GTV1", "ITV"], ("GTV1", "gtv_variant")),
        (["GTV", "GTV 2"], ("GTV", "gtv")),
    ],
)
def test_select(names, expected):
    assert select_target_roi(names) == expected


@pytest.mark.parametrize(
    "names",
    [
        ["PTV"],
        ["NEWPTVMASS1", "PTV"],
        ["Lung - CTV", "rt lung-ctv .5"],
        ["GTV_Node"],
        ["GTV_PTV"],
        [],
    ],
)
def test_unusable(names):
    assert select_target_roi(names) is None


def test_ptv_in_priority_refused():
    with pytest.raises(ValueError):
        select_target_roi(["PTV"], priority=("gtv", "ptv"))


@pytest.mark.parametrize(
    "names,low",
    [
        (["CTV", "GTV 2", "GTV 3", "ITV", "PTV"], "GTV 2"),
        (["GTV2", "GTV3", "GTV4", "lung-ctv", "ITV"], "GTV2"),
        (["GTV #2", "GTV #1", "Lung - CTV", "ITV"], "GTV #1"),
        (["GTV CT3", "GTV CT2", "ITV"], "GTV CT2"),
        (["GTV 1", "GTV 2", "ITV"], "GTV 1"),
        (["CTV", "GTV5", "GTV1", "GTV3", "ITV"], "GTV1"),
        (["gtv_3", "gtv_1", "gtv_2", "ITV"], "gtv_1"),
        (["GTV10", "GTV2", "ITV"], "GTV2"),
    ],
)
def test_numbered_lowest(names, low):
    sel, tier = select_target_roi(names)
    assert tier == "gtv_numbered" and contour_name(sel) == low and sel.startswith("lowest:")


def test_volume_only_for_itv_vs_mip():
    def boom(n):
        raise AssertionError("volume used outside ITV vs MIP")

    for names in (
        ["GTV2", "GTV3", "ITV"],
        ["GTV00", "GTV50", "GTV10", "ITV"],
        ["GTVexp", "ITV"],
        ["ITV", "CTV"],
    ):
        select_target_roi(names, volume=boom)


@pytest.mark.parametrize(
    "names,expected",
    [
        (["GTV00", "GTV10", "GTV30", "GTV50", "GTV90", "ITV"], ("GTV50", "gtv_4d")),
        (
            ["GTV00", "GTV10", "GTV20", "GTV30", "GTV40", "GTV60", "ITV"],
            ("ITV", "itv"),
        ),  # no GTV50, no exhale
        ([f"GTV_{i}" for i in range(10)] + ["ITV", "PTV"], ("GTV_5", "gtv_4d")),
        (["GTV_0", "GTV_1", "GTV_2", "GTV_3", "GTV_4", "GTV_5", "ITV"], ("GTV_5", "gtv_4d")),
        (["CTV", "GTVexp", "GTVinsp", "ITV", "PTV"], ("GTVexp", "gtv_4d")),
        (["CTV", "Exp GTV", "Ins GTV", "Med Exp GTV", "ITV"], ("Exp GTV", "gtv_4d")),
        (["GTV_Expiration", "GTV_Free", "GTV_Inspiratio", "ITV"], ("GTV_Expiration", "gtv_4d")),
        (
            ["+ LNs GTV - expiration", "Tumor GTV - expiration", "ITV"],
            ("Tumor GTV - expiration", "gtv_4d"),
        ),
        (["GTVnodalexhale", "ITV"], ("ITV", "itv")),
    ],
)
def test_4d(names, expected):
    assert select_target_roi(names) == expected


def test_4d_goes_before_itv_and_after_numbered():
    assert select_target_roi(["GTV50", "GTV00", "GTV10", "ITV"])[1] == "gtv_4d"
    assert select_target_roi(["GTV2", "GTV3", "GTVexp", "ITV"])[1] == "gtv_numbered"


@pytest.mark.parametrize(
    "n", ["MIP GTV", "GTV_MIP", "GTVMIP", "GTV - MIP", "GTV_MIP(2)", "mip_gtv"]
)
def test_mip_gtv_is_itv_tier(n):
    assert select_target_roi(["CTV", n, "PTV"]) == (n, "itv")  # beats CTV


def test_itv_vs_mip_smaller_volume_wins():
    v = {"ITV": 30.0, "MIP GTV": 12.0}.get
    assert select_target_roi(["ITV", "MIP GTV"], volume=v) == ("MIP GTV", "itv")
    v = {"ITV": 10.0, "MIP GTV": 12.0}.get
    assert select_target_roi(["MIP GTV", "ITV", "CTV"], volume=v) == ("ITV", "itv")
    assert select_target_roi(["MIP GTV", "ITV"], volume={"ITV": 5, "MIP GTV": 5}.get) == (
        "ITV",
        "itv",
    )  # tie
    assert select_target_roi(["MIP GTV", "ITV"]) == ("ITV", "itv")  # no volumes -> plain ITV


def test_single_itv_or_mip_needs_no_volume():
    def boom(n):
        raise AssertionError("volume must not be consulted")

    assert select_target_roi(["MIP GTV", "CTV"], volume=boom) == ("MIP GTV", "itv")
    assert select_target_roi(["ITV", "CTV"], volume=boom) == ("ITV", "itv")
    assert select_target_roi(["GTV", "ITV", "MIP GTV"], volume=boom) == ("GTV", "gtv")
    assert select_target_roi(["GTV 2", "GTV 3", "ITV", "MIP GTV"], volume=boom)[1] == "gtv_numbered"


@pytest.mark.parametrize(
    "name",
    [
        "Total Lung -GTV",
        "Total Lung-CTV",
        "L hilar CTV (GTV + 5mm)",
        "CTV UPPER  =  upper gtv + 5mm",
    ],
)
def test_composites_never_gtv(name):
    assert select_target_roi([name]) is None


@pytest.mark.parametrize(
    "names", [["CTV", "GTV_PET", "PET GTV", "ITV"], ["CTV", "GTVnodes", "ITV", "ITVprimary"]]
)
def test_pet_and_nodes_only_stay_on_itv(names):
    assert select_target_roi(names)[1] == "itv"


def test_4d_paths_and_ambiguity():
    s = select_target_roi(["GTV00", "GTV10", "GTV20", "GTV50", "ITV"])
    assert s == ("GTV50", "gtv_4d") and phase_path(s[0]) == "phase50"
    s = select_target_roi([f"GTV_{i}" for i in range(10)] + ["ITV"])
    assert s == ("GTV_5", "gtv_4d") and phase_path(s[0]) == "phase_digit5"
    s = select_target_roi(["GTVexp", "GTVinsp", "ITV"])
    assert phase_path(s[0]) == "exhale"
    # phase set without a 50% member falls back to the exhale GTV
    assert select_target_roi(["GTV00", "GTV10", "GTV20", "GTVexp", "ITV"]) == ("GTVexp", "gtv_4d")
    # several exhale-like contours: lowest-numbered wins (numbered rule within the set)
    assert select_target_roi(["gtv5 - exp2", "gtv4 - exp", "ITV"]) == ("gtv4 - exp", "gtv_4d")
    # unnumbered / tied exhale sets are not guessed: fall through to ITV and are flagged
    assert select_target_roi(["GTVexp", "exp_gtv", "ITV"]) == ("ITV", "itv")
    assert exhale_ambiguous(["GTVexp", "exp_gtv", "ITV"]) and not exhale_ambiguous(
        ["gtv5 - exp2", "gtv4 - exp"]
    )
    assert select_target_roi(["GTVexp", "exp_gtv", "CTV"]) == ("CTV", "ctv")
    assert select_target_roi(["GTV00", "GTV10", "GTV20", "ITV"]) == ("ITV", "itv")


def test_exhale_regex_not_expansion():
    assert select_target_roi(["GTV expansion", "GTV_exp5mm", "ITV"]) == ("ITV", "itv")
    assert select_target_roi(["GTV_exp", "ITV"]) == ("GTV_exp", "gtv_4d")
    assert select_target_roi(["gtv exhale", "ITV"]) == ("gtv exhale", "gtv_4d")
    assert select_target_roi(["GTV_Expiration", "ITV"]) == ("GTV_Expiration", "gtv_4d")


def test_phase_set_with_numbered_duplicates():
    names = ["GTV1", "GTV2", "GTV00", "GTV10", "GTV20", "GTV50", "ITV"]
    sel, tier = select_target_roi(names)
    assert tier == "gtv_numbered" and contour_name(sel) == "GTV1"
    # lone single-digit leftover next to a phase set stays a phase (GTV50)
    assert select_target_roi(["GTV00", "GTV10", "GTV20", "GTV50", "GTV8", "ITV"]) == (
        "GTV50",
        "gtv_4d",
    )


def test_exhale_regex_not_margin_expansion():
    assert select_target_roi(["GTV exp 5mm", "GTV_exp_5mm", "ITV"]) == ("ITV", "itv")
    assert select_target_roi(["gtv4 - exp", "ITV"]) == ("gtv4 - exp", "gtv_4d")
