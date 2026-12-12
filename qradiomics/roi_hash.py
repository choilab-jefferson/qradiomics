"""Public ROI hashes: ``roi_hash`` and ``source_roi_hash``.

Light module (numpy and hashlib only, no dependency on ``qradiomics.contract``) so that
xrad and other tools can import the hash definitions directly.

Axis convention: the mask array is in ``sitk.GetArrayFromImage`` order (z,y,x); spacing,
origin and every ``*_mm`` value are in SimpleITK x,y,z order. Callers select the label
first, e.g. ``mask_arr = (sitk.GetArrayFromImage(mask) == label).astype(np.uint8)``.

Byte layouts, in this order (both use ``hashlib.blake2b(digest_size=16)``)::

    roi_hash(mask, spacing_mm):
        h.update(np.ascontiguousarray((np.asarray(mask) > 0).astype(np.uint8)).tobytes())  # z,y,x, binarized (> 0)
        h.update(np.asarray(spacing_mm, dtype="<f8").tobytes())                # x,y,z

    source_roi_hash(mask_arr, spacing, origin, direction):
        h.update(np.ascontiguousarray((np.asarray(mask_arr) > 0).astype(np.uint8)).tobytes())  # z,y,x, binarized (> 0)
        h.update(np.asarray(spacing,   dtype="<f8").tobytes())                # mask.GetSpacing(), (x,y,z), 3 values
        h.update(np.asarray(origin,    dtype="<f8").tobytes())                # mask.GetOrigin(), (x,y,z), 3 values
        h.update(np.asarray(direction, dtype="<f8").tobytes())                # mask.GetDirection(), 9 values row-major as sitk returns them

Spacing, origin and direction are little-endian float64 (``<f8``). On binary {0,1} masks
on little-endian hosts, ``roi_hash`` equals the pre-1.0 ``qradiomics.contract.roi_hash``.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

__all__ = ["roi_hash", "source_roi_hash"]


def _mask_bytes(mask) -> bytes:
    return np.ascontiguousarray((np.asarray(mask) > 0).astype(np.uint8)).tobytes()


def roi_hash(mask: np.ndarray, spacing_mm: Sequence[float]) -> str:
    """Content hash of a binarized mask plus its voxel spacing.

    Spacing is part of the hash because the same voxel array at different spacing is a
    different physical ROI.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(_mask_bytes(mask))
    h.update(np.asarray(spacing_mm, dtype="<f8").tobytes())
    return h.hexdigest()


def source_roi_hash(mask_arr, spacing, origin, direction) -> str:
    """Hash of the NATIVE mask (before any crop or resample) plus its full geometry.

    See the module docstring for the byte layout. The mask is binarized (``> 0``) here.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(_mask_bytes(mask_arr))
    h.update(np.asarray(spacing, dtype="<f8").tobytes())
    h.update(np.asarray(origin, dtype="<f8").tobytes())
    h.update(np.asarray(direction, dtype="<f8").tobytes())
    return h.hexdigest()
