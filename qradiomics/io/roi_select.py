"""Target-ROI selection: GTV -> ITV -> CTV, never PTV, no volume comparison.

Per patient the first matching tier wins; within a tier the rule is positional,
except ITV vs MIP GTV (volume):

GTV category
  1. ``gtv``          exact ``GTV`` (case-insensitive)
  2. ``gtv_variant``  primary-GTV variants: ``GTV_Lung``, ``GTV-Lung``, ``GTV1``,
                      ``GTV_1``, ``GTV-1``, ``GTV_Primary``, ``GTV-PRIMARY-CT``,
                      ``GTVP``, ``GTVtumour``/``GTVtumor``
  3. ``gtv_numbered`` >=2 numbered duplicate GTV contours (``GTV 2``, ``GTV #1``,
                      ``GTV CT2``, ``gtv_1``): the LOWEST-numbered one
                      (``lowest:<name> of <n1>|<n2>|...``). No union. Rationale:
                      the intent is the LARGEST contour (the main tumour); it is
                      usually drawn first, so lowest number is the rule (no volume
                      comparison). ``select_roi.py`` flags patients where the
                      lowest-numbered contour is not the largest.
  4. ``gtv_4d``       4DCT: the middle (50%) phase or exhale. ``GTV00..GTV90`` ->
                      ``GTV50``; ``GTV_0..GTV_9`` -> ``GTV_5``; exp/insp naming (or a
                      phase set without a 50% member) -> the exhale/expiration GTV.
                      Several exhale-like contours: the lowest-numbered one (``gtv4 - exp`` over
                      ``gtv5 - exp2``); unnumbered/tied sets are not guessed: they fall
                      through to ITV/CTV and are flagged (``exhale_ambiguous``)
ITV category
  5. ``itv``          exact ``ITV`` and/or a MIP GTV (``MIP GTV``, ``GTV_MIP``,
                      ``GTVMIP``). When both exist, the one with the SMALLER voxel
                      volume wins (the single volume comparison in this module;
                      needs the ``volume`` callable, else plain ITV). When only
                      one exists it is used, ahead of CTV.
CTV category
  6. ``ctv``          exact ``CTV``

Across target-volume types the smaller one is preferred, hence the order
GTV -> ITV/MIP GTV (smaller of the two) -> CTV.

Any name containing ``PTV``, organ-minus-target composites (``Total Lung -GTV``,
``Lung - CTV``) and margin expressions (``CTV ... (GTV + 5mm)``) are never
selected; nodal and PET-only GTVs are not primary GTVs and are ignored.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, Optional, Sequence, Tuple

DEFAULT_PRIORITY: Tuple[str, ...] = (
    "gtv",
    "gtv_variant",
    "gtv_numbered",
    "gtv_4d",
    "itv",
    "ctv",
)

_GTV_VARIANT = re.compile(
    r"^gtv[\s_\-]*(?:lung|p|primary|primary[\s_\-]*ct|lung[\s_\-]*1|1[\s_\-]*lung|tumou?r)$"
)
_GTV_NUMBERED = re.compile(r"^gtv[\s_\-]*(?:ct)?[\s_\-]*#?\s*(\d{1,2})$")
_GTV_PHASE2 = re.compile(r"^gtv[\s_\-]*\d\d")  # 4D phases GTV00..GTV90
_MIP_GTV = re.compile(r"^(?:mip[\s_\-]*gtv|gtv[\s_\-]*mip)\s*(?:\(\d\))?$")
_EXHALE = re.compile(r"exp(?:ir\w*)?(?![a-z]|[\s_]*\d+\s*[mc]m)|exhal\w*")
_NOT_PRIMARY = re.compile(r"node|nodal|\bln|lns|\bmed|hln|pet")


def normalize(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def is_forbidden(name: str) -> bool:
    """True for PTV-containing names, margin expressions and organ-minus-target composites."""
    n = normalize(name)
    if "ptv" in n or re.search(r"\(\s*[gic]tv\b|[gic]tv\s*\+", n):
        return True
    return bool(re.search(r"(?:lung|heart|esoph|cord|oar|body)\s*[-+]|[-]\s*(?:gtv|itv|ctv)\b", n))


def classify(name: str) -> Optional[str]:
    """Tier of a single name (``gtv|gtv_variant|gtv_numbered|gtv_4d|itv|ctv``) or None."""
    if is_forbidden(name):
        return None
    n = normalize(name)
    if n == "gtv":
        return "gtv"
    if _GTV_VARIANT.match(n):
        return "gtv_variant"
    if _GTV_NUMBERED.match(n):
        return "gtv_numbered"
    if n == "itv" or _MIP_GTV.match(n):
        return "itv"
    if n == "ctv":
        return "ctv"
    if "gtv" in n and _EXHALE.search(n) and not _NOT_PRIMARY.search(n):
        return "gtv_4d"
    return None


def _is_phase_set(pieces: Sequence[str], names: Sequence[str]) -> bool:
    """Numbered GTVs that are 4D phases rather than duplicate tumour contours."""
    if sum(1 for n in names if _GTV_PHASE2.match(normalize(n))) >= 3:
        return True
    digits = {int(_GTV_NUMBERED.match(normalize(n)).group(1)) for n in pieces}
    return digits == set(range(10)) or (len(pieces) >= 6 and 0 in digits)


def _num(name: str) -> int:
    return int(_GTV_NUMBERED.match(normalize(name)).group(1))


def _phase_pick(pieces: Sequence[str], names: Sequence[str]) -> Optional[str]:
    """GTV50 of a phase set (GTV50, or digit 5 of GTV_0..GTV_9)."""
    two = [n for n in pieces if _GTV_PHASE2.match(normalize(n))]
    if two:
        return next((n for n in two if re.fullmatch(r"gtv[\s_\-]*50", normalize(n))), None)
    return next((n for n in pieces if _num(n) == 5), None)


def _exhale_num(name: str) -> Optional[int]:
    m = re.search(r"gtv[\s_\-]*#?(\d+)", normalize(name))
    return int(m.group(1)) if m else None


def phase_path(selected: str) -> str:
    """Which 4D rule produced a ``gtv_4d`` selection: phase50, phase_digit5 or exhale."""
    n = normalize(selected)
    if re.fullmatch(r"gtv[\s_\-]*50", n):
        return "phase50"
    if _GTV_NUMBERED.match(n) and int(_GTV_NUMBERED.match(n).group(1)) == 5:
        return "phase_digit5"
    return "exhale"


def contour_name(selected: str) -> str:
    """The single contour behind a selection (strips ``lowest:<n> of ...``)."""
    if selected.startswith("lowest:"):
        return selected[len("lowest:") :].split(" of ", 1)[0]
    return selected


def select_target_roi(
    names: Iterable[str],
    priority: Sequence[str] = DEFAULT_PRIORITY,
    volume: Optional[Callable[[str], float]] = None,
) -> Optional[Tuple[str, str]]:
    """Pick ``(selection, tier)`` from ``names`` by ``priority``; None if unusable.

    ``selection`` is the contour name, or ``lowest:<name> of <names>`` for the
    numbered-duplicate tier (use :func:`contour_name` to get the contour).
    ``volume(name)`` is consulted only to choose between ITV and a MIP GTV.
    """
    if "ptv" in {p.lower() for p in priority}:
        raise ValueError("PTV must never be used as a target ROI")
    names = list(names)
    tiers = {n: classify(n) for n in names}
    pieces = [n for n in names if tiers[n] == "gtv_numbered"]
    phase = bool(pieces) and _is_phase_set(pieces, names)
    # two-digit phase names are not tumour duplicates: a phase set that also has >=2
    # plain numbered contours (GTV1, GTV2, GTV00..GTV90) still goes through the
    # numbered rule; a lone leftover (GTV8 next to GTV00..GTV90) stays phase.
    phase2 = {n for n in pieces if _GTV_PHASE2.match(normalize(n))}
    dups = [n for n in pieces if n not in phase2] if phase and phase2 else []
    if len(dups) < 2:
        dups = [] if phase else pieces
    for tier in priority:
        if tier == "gtv_numbered":
            if dups:
                if len(dups) == 1:
                    return dups[0], "gtv_variant"
                low = min(dups, key=lambda n: (_num(n), dups.index(n)))
                return f"lowest:{low} of " + "|".join(dups), tier
            continue
        if tier == "gtv_4d":
            if phase:
                pick = _phase_pick(pieces, names)
                if pick:
                    return pick, tier
            ex = [n for n in names if tiers[n] == "gtv_4d"]
            if len(ex) == 1:
                return ex[0], tier
            if len(ex) > 1:
                # several exhale-like contours: lowest number after "gtv"; unnumbered
                # or tied sets fall through to ITV/CTV (see exhale_ambiguous)
                nums = [_exhale_num(n) for n in ex]
                if None not in nums and nums.count(min(nums)) == 1:
                    return ex[nums.index(min(nums))], tier
            continue
        cands = [n for n in names if tiers[n] == tier]
        if tier == "itv":
            cands.sort(key=lambda n: normalize(n) != "itv")  # exact ITV first
            mips = [n for n in cands if normalize(n) != "itv"]
            if cands and normalize(cands[0]) == "itv" and mips and volume is not None:
                if volume(mips[0]) < volume(cands[0]):  # tie -> ITV
                    return mips[0], tier
        if cands:
            return cands[0], tier
    return None


def exhale_ambiguous(names: Iterable[str]) -> bool:
    """True when several exhale-like GTVs exist that the numbered rule cannot order."""
    ex = [n for n in names if classify(n) == "gtv_4d"]
    if len(ex) < 2:
        return False
    nums = [_exhale_num(n) for n in ex]
    return None in nums or nums.count(min(nums)) > 1
