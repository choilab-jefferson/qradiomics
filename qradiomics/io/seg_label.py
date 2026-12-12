"""Slicer multi-segment ``*.seg.nrrd`` -> binary label NRRD (selected layers OR-ed).

Supported layout (verified on all NSCLC-Cetuximab files): 4D, list axis first
(``kinds: list domain domain domain``), ``sizes[0] == n_segments`` and segment
``i`` stored on list index ``i``. Files with ``Segment*_Layer`` or
``Segment*_LabelValue`` keys (shared layers / non-binary labels) are refused
loudly instead of being mis-indexed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np


def read_segments(path) -> List[Tuple[int, str]]:
    """Return ``[(layer_index, name)]`` from a seg.nrrd header (no pixel data)."""
    import nrrd

    hdr = nrrd.read_header(str(path))
    if hdr.get("dimension") != 4:
        raise ValueError(f"{path}: expected a 4D seg.nrrd, got dimension {hdr.get('dimension')}")
    if list(hdr.get("kinds", []))[:1] != ["list"]:
        raise ValueError(f"{path}: list axis is not first (kinds={hdr.get('kinds')})")
    bad = [k for k in hdr if re.match(r"Segment\d+_(Layer|LabelValue)$", k)]
    if bad:
        raise ValueError(f"{path}: unsupported layer/label-value keys {bad[:3]}")
    segs = {}
    for k, v in hdr.items():
        m = re.match(r"Segment(\d+)_Name$", k)
        if m:
            segs[int(m.group(1))] = str(v)
    n = int(hdr["sizes"][0])
    if sorted(segs) != list(range(n)):
        raise ValueError(f"{path}: sizes[0]={n} != {len(segs)} named segments")
    return sorted(segs.items())


def load_seg(seg_path):
    """Read the whole seg.nrrd: ``(data[list, x, y, z], header)``."""
    import nrrd

    return nrrd.read(str(seg_path))


def layers_mask(data, layers: Sequence[int]) -> np.ndarray:
    """OR of the given list-axis layers (a single layer = that segment) as a bool array (x, y, z)."""
    layers = [int(i) for i in layers]
    if not layers:
        raise ValueError("no layers selected")
    if data.ndim != 4 or max(layers) >= data.shape[0] or min(layers) < 0:
        raise ValueError(f"layers {layers} invalid for shape {data.shape}")
    mask = np.zeros(data.shape[1:], dtype=bool)
    for i in layers:
        mask |= data[i] > 0
    return mask


def voxel_volume_cc(hdr) -> float:
    """Volume of one voxel in cc (mm^3 / 1000) from ``space directions``."""
    dirs = np.array(hdr["space directions"][1:], dtype=float)
    return float(abs(np.linalg.det(dirs)) / 1000.0)


def mask_volume_cc(data, hdr, layers: Sequence[int]) -> float:
    """Volume in cc of the mask of ``layers``."""
    return float(layers_mask(data, layers).sum()) * voxel_volume_cc(hdr)


def write_target_label(seg_path, layers: Iterable[int], out_path, loaded=None) -> Path:
    """OR the given list-axis ``layers`` into one uint8 label NRRD at ``out_path``.

    ``loaded`` = ``(data, hdr)`` from :func:`load_seg` avoids re-reading the file.
    """
    import SimpleITK as sitk

    from qradiomics.atomic.io import save_image

    layers = [int(i) for i in layers]
    data, hdr = loaded if loaded is not None else load_seg(seg_path)
    try:
        mask = layers_mask(data, layers)
    except ValueError as e:
        raise ValueError(f"{seg_path}: {e}") from None
    img = sitk.GetImageFromArray(mask.transpose(2, 1, 0).astype(np.uint8))
    dirs = np.array(hdr["space directions"][1:], dtype=float)  # rows = axis vectors
    spacing = np.linalg.norm(dirs, axis=1)
    img.SetSpacing(tuple(float(x) for x in spacing))
    img.SetOrigin(tuple(float(x) for x in hdr["space origin"]))
    if (
        "left-posterior" in str(hdr.get("space", ""))
        or str(hdr.get("space")).lower() == "left-posterior-superior"
    ):
        d = (dirs / spacing[:, None]).T  # columns = axis unit vectors
        img.SetDirection(tuple(float(x) for x in d.flatten()))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(img, out_path)
    return out_path


def layers_for_manifest_row(layer_index) -> List[int]:
    """Parse a roi_manifest.csv ``layer_index`` ('3' or '1|2|3') into a list."""
    return [int(float(x)) for x in str(layer_index).split("|") if str(x) != ""]
