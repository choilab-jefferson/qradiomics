"""Provenance sidecar for ``qr extract`` (``features.provenance.parquet``).

Geometry is read from the SimpleITK image and mask, so every engine (pyradiomics,
rtools, pysera) gets the same record; PyRadiomics diagnostics are not used.
One row per row of the output features file. Without an ``object_id`` manifest column,
every row of a repeated patient_id (e.g. multi-lesion manifests) gets ``provenance_error``
and null hash/crop fields: there is no per-row key to match it to a manifest row. With an
``object_id`` column (opt-in by data) rows are keyed on (patient_id, ``object_id``) and
the sidecar gains an ``object_id`` column after patient_id; a repeated patient_id with
distinct object_ids is valid, a duplicate (patient_id, object_id) still gets
``provenance_error``.
Producer side only: this does not touch the encoder contract.

Column notes (all spacings, ``crop_center_mm`` and ``crop_size_mm`` are mm, tuples of
float in SimpleITK x,y,z order):

- ``source_roi``: hash of the NATIVE mask (see :func:`qradiomics.roi_hash.source_roi_hash`). This is the
  ONLY cross-tool join key.
- ``roi``: ``qradiomics.roi_hash.roi_hash`` of the mask after a full-grid nearest-neighbour
  resample. Intra-qradiomics only: it will not match xrad's crop+pad grid or
  PyRadiomics' own grid, so never join on it.
- ``roi_label``: str; manifest label name (``roi_label``/``roi_name``/``label_name``
  column) if present, else the integer label used.
- ``resample_factor``: native / resampled spacing per axis (x,y,z).
- ``crop_center_mm``: tight mask bbox centre in world LPS.
- ``crop_size_mm``: tight mask bbox extent (no pad) along the image index axes
  i,j,k, in mm; under a rotated direction these are not world x,y,z.
- ``provenance_error``: null on good rows; the message when the ROI is ambiguous.
- Multi-engine runs: one row per output row; resampling columns reflect PyRadiomics
  if it is among the engines (rtools/pysera do not resample).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import SimpleITK as sitk

from qradiomics.roi_hash import (  # noqa: F401  (source_roi_hash re-exported)
    roi_hash,
    source_roi_hash,
)

logger = logging.getLogger(__name__)

SIDECAR_NAME = "features.provenance.parquet"
COLUMNS = (
    "patient_id",
    "image_path",
    "mask_path",
    "source_roi",
    "roi",
    "roi_label",
    "native_spacing_mm",
    "resampled_spacing_mm",
    "resample_factor",
    "crop_center_mm",
    "crop_size_mm",
    "bin_width",
    "normalize",
    "extractor",
    "extractor_version",
    "provenance_error",
)
_ROI_NAME_COLUMNS = ("roi_label", "roi_name", "label_name")


def _oid(v: Any) -> str:
    """Normalised object_id text: missing -> ''."""
    return "" if v is None or pd.isna(v) else str(v)


def sidecar_path(features_path: Path) -> Path:
    return Path(features_path).with_name(SIDECAR_NAME)


class AmbiguousROIError(ValueError):
    """No unambiguous ROI: label absent with several non-zero values, or empty mask."""


def _hash_mask(mask, label: Optional[int], mask_path: str = "") -> tuple:
    """``(source_roi, label_used, binarized_arr)`` of ``mask``.

    ``label`` None means none was configured: use 1 if present, else fall back to the mask's single non-zero value; several values
    (or an empty mask) raise. An explicit label that is absent raises. Never a guess.
    """
    raw = sitk.GetArrayFromImage(mask)
    explicit = label is not None  # None = nothing configured; the engines then use 1
    if not explicit:
        label = 1
    used = label
    if not (raw == label).any():
        values = np.unique(raw[raw != 0])
        if explicit or len(values) != 1:
            raise AmbiguousROIError(
                f"{mask_path}: {'explicit ' if explicit else ''}label {label} absent; non-zero values found: "
                f"{[int(v) for v in values]}" + (" (empty mask)" if len(values) == 0 else "")
            )
        used = int(values[0])
    arr = (raw == used).astype(np.uint8)
    src = source_roi_hash(arr, tuple(mask.GetSpacing()), mask.GetOrigin(), mask.GetDirection())
    return src, used, arr


def mask_geometry(
    image_path: str,
    mask_path: str,
    label: Optional[int] = None,
    resampled_spacing: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Geometry and ROI hashes of one (image, mask) pair.

    Convention (fixed, shared by every column): ``mask_arr =
    (sitk.GetArrayFromImage(mask) == label).astype(np.uint8)`` (numpy z,y,x order)
    and ``spacing = tuple(mask.GetSpacing())`` (SimpleITK x,y,z order). All
    ``*_spacing_mm``, ``crop_center_mm`` and ``crop_size_mm`` values are in mm in
    SimpleITK x,y,z order; the centre is the mask bbox centre in world LPS.

    ``source_roi`` is ``source_roi_hash`` on the native mask, ``roi`` is
    ``qradiomics.roi_hash.roi_hash`` after resampling the mask to ``resampled_spacing`` (without resampling it is
    ``roi_hash`` of the native mask). The resample is ``sitk.Resample`` with
    nearest-neighbour over the whole mask grid; PyRadiomics resamples only the
    padded bbox, so ``roi`` is a close stand-in, not PyRadiomics' exact grid.
    ``label`` None: 1 if present, else the mask's single non-zero value (returned as
    ``label``). An explicit ``label`` absent from the mask raises. Otherwise (several non-zero values, or an
    empty mask) ``AmbiguousROIError`` is raised.
    """
    from qradiomics.atomic.io import load_image

    image = load_image(image_path)
    mask = load_image(mask_path)
    source_roi, used, arr = _hash_mask(mask, label, str(mask_path))
    sel = sitk.GetImageFromArray(arr)
    sel.CopyInformation(mask)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(sel, sitk.sitkUInt8))
    box = stats.GetBoundingBox(1)
    dim = mask.GetDimension()
    start, size = box[:dim], box[dim:]
    centre = mask.TransformContinuousIndexToPhysicalPoint(
        [s + (n - 1) / 2.0 for s, n in zip(start, size)]
    )
    spacing = mask.GetSpacing()
    roi = roi_hash(arr, tuple(spacing))
    if resampled_spacing is not None:
        target = [float(v) for v in resampled_spacing]
        new_size = [
            max(1, int(round(n * s / t))) for n, s, t in zip(mask.GetSize(), spacing, target)
        ]
        res = sitk.Resample(
            sel,
            new_size,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            mask.GetOrigin(),
            target,
            mask.GetDirection(),
            0,
            sitk.sitkUInt8,
        )
        roi = roi_hash(sitk.GetArrayFromImage(res), tuple(res.GetSpacing()))
    return {
        "native_spacing_mm": [float(s) for s in image.GetSpacing()],
        "crop_center_mm": [float(c) for c in centre],
        "crop_size_mm": [float(n * s) for n, s in zip(size, spacing)],
        "label": used,
        "source_roi": source_roi,
        "roi": roi,
    }


def engine_version(engine: str) -> str:
    try:
        if engine == "pyradiomics":
            import radiomics

            return str(radiomics.__version__)
        if engine == "pysera":
            import pysera

            return str(pysera.__version__)
    except Exception:
        return "unknown"
    from qradiomics import __version__

    return f"qradiomics-{__version__}"


PYSERA_ROI_UNVERIFIED = "roi-rule-unverified:pysera"


def _n_nonzero_values(mask_path: str) -> int:
    from qradiomics.atomic.io import load_image

    raw = sitk.GetArrayFromImage(load_image(mask_path))
    return int(np.unique(raw[raw != 0]).size)


def _native_spacing(image_path: str) -> Optional[List[float]]:
    from qradiomics.atomic.io import load_image

    try:
        return [float(v) for v in load_image(image_path).GetSpacing()]
    except Exception:
        return None


def engine_label_settings(engines: Sequence[str], settings: Dict[str, Any]) -> List[Optional[int]]:
    """Distinct configured labels, one per engine group (None = not configured).

    pyradiomics reads ``label`` (its own default is 1), rtools reads ``rtools_label``
    (default 1), pysera has no label setting. Only labels actually set are explicit.
    """
    per_engine = {
        "pyradiomics": settings.get("label"),
        "rtools": settings.get("rtools_label"),
        "pysera": None,
    }
    out: List[Optional[int]] = []
    for e in engines:
        v = per_engine.get(e)
        v = int(v) if v is not None else None
        if v not in out:
            out.append(v)
    return out or [None]


def build_sidecar(
    manifest: pd.DataFrame,
    patient_ids: Sequence[str],
    engines: Sequence[str],
    settings: Dict[str, Any],
    object_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Provenance rows for ``patient_ids`` (the output rows, in order).

    ``object_ids`` (parallel to ``patient_ids``) opts in to the (patient_id, object_id)
    row key: rows are matched on both, only a duplicate (patient_id, object_id) is
    ambiguous, and the result gains an ``object_id`` column after patient_id. Without
    it the behaviour below is unchanged.

    ``manifest`` rows are matched by ``patient_id``. A repeated patient_id cannot be
    matched to its output rows (failed rows are dropped, ``--jobs>1`` reorders,
    multi-engine merges multiply rows), so EVERY row of a repeated id gets
    ``provenance_error``. The label is resolved per engine exactly as the engine
    does (:func:`engine_label_settings`); engines that resolve to different labels
    for a case also give ``provenance_error``. Resampling is applied by PyRadiomics
    only, so rtools/pysera record factor 1. A per-case failure fills
    ``provenance_error`` for that row only.
    """
    keyed = object_ids is not None
    if keyed and "object_id" not in manifest.columns:
        raise ValueError("object_ids given but the manifest has no object_id column")
    columns = list(COLUMNS)
    if keyed:
        columns.insert(1, "object_id")
    queues: Dict[Any, List[Any]] = {}
    for _, r in manifest.iterrows():
        k = (str(r["patient_id"]), _oid(r["object_id"])) if keyed else str(r["patient_id"])
        queues.setdefault(k, []).append(r)
    # ``resample_spacing_mm`` is the explicit ``qr extract --resample`` for rtools/pysera (#36).
    resampled_cfg = settings.get("resample_spacing_mm") or (
        settings.get("resampledPixelSpacing") if "pyradiomics" in engines else None
    )
    if "pyradiomics" in engines:
        bin_width = float(settings.get("binWidth", 25))
    else:
        bin_width = float(settings["binWidth"]) if settings.get("binWidth") is not None else None
    repeated = {k for k, v in queues.items() if len(v) > 1}
    cfg_labels = engine_label_settings(engines, settings)
    rows: List[Dict[str, Any]] = []
    for i, pid in enumerate(patient_ids):
        oid = _oid(object_ids[i]) if keyed else None
        key = (str(pid), oid) if keyed else str(pid)
        what = f"{pid}/{oid}" if keyed else f"{pid}"
        q = queues.get(key)
        if not q:
            row = {c: None for c in columns}
            row.update(patient_id=str(pid), provenance_error=f"{what}: not in manifest")
            if keyed:
                row["object_id"] = oid
            rows.append(row)
            continue
        r = q[0]
        label = cfg_labels[0]
        image_path, mask_path = str(r["image_path"]), str(r["mask_path"])
        row: Dict[str, Any] = {c: None for c in columns}
        row.update(patient_id=str(pid), image_path=image_path, mask_path=mask_path)
        if keyed:
            row["object_id"] = oid
        try:
            if key in repeated:
                raise AmbiguousROIError(
                    f"{what}: ambiguous: repeated (patient_id, object_id); give each lesion a unique id"
                    if keyed
                    else f"{pid}: ambiguous: repeated patient_id; give each lesion a unique id"
                )
            if "pysera" in engines and _n_nonzero_values(mask_path) > 1:
                # pysera keeps every non-zero label (filter_rois, no label setting), not
                # the ``==1`` voxels the sidecar hashes: do not record an unverified ROI.
                raise AmbiguousROIError(PYSERA_ROI_UNVERIFIED)
            g = mask_geometry(image_path, mask_path, cfg_labels[0], resampled_cfg or None)
            for other in cfg_labels[1:]:
                g2 = mask_geometry(image_path, mask_path, other, resampled_cfg or None)
                if g2["label"] != g["label"]:
                    raise AmbiguousROIError(
                        f"{mask_path}: engines resolve different labels "
                        f"({g['label']} vs {g2['label']})"
                    )
        except AmbiguousROIError as e:
            logger.warning("provenance: %s", e)
            row["provenance_error"] = str(e)
            g = {"label": None, "native_spacing_mm": _native_spacing(image_path)}
        except Exception as e:
            logger.warning("provenance geometry failed for %s: %s", pid, e)
            row["provenance_error"] = f"{type(e).__name__}: {e}"
            g = {"label": None}
        native = g.get("native_spacing_mm")
        if native is not None and resampled_cfg:
            resampled = [float(v) for v in resampled_cfg]
            factor = [n / s for n, s in zip(native, resampled)]
        else:
            resampled = native
            factor = [1.0] * len(native) if native else None
        name = next((r[c] for c in _ROI_NAME_COLUMNS if c in r.index and pd.notna(r[c])), None)
        if name is None:
            name = g["label"] if g.get("label") is not None else label if label is not None else 1
        row.update(
            source_roi=g.get("source_roi"),
            roi=g.get("roi"),
            roi_label=str(name),
            native_spacing_mm=native,
            resampled_spacing_mm=resampled,
            resample_factor=factor,
            crop_center_mm=g.get("crop_center_mm"),
            crop_size_mm=g.get("crop_size_mm"),
            bin_width=bin_width,
            normalize=bool(settings.get("normalize", False)),
            extractor="+".join(engines),
            extractor_version="+".join(engine_version(e) for e in engines),
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)
