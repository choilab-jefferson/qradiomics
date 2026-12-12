"""
Radiomics extraction service (sync API).

This module encapsulates PyRadiomics extraction logic so the JobWorker
can delegate extraction without holding PyRadiomics-specific code inline.
The API is synchronous so it can be executed inside a threadpool by callers.
"""
from __future__ import annotations

import csv
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

# pyradiomics is an optional extra (see pyproject.toml). It cannot be installed
# from PyPI on Python 3.10+, so point at the git install rather than at the
# extra name, which would not resolve either. The native ``rtools`` engine is
# the default and needs no pyradiomics.
PYRADIOMICS_INSTALL_HINT = (
    "pyradiomics is an optional dependency and is not installed. Install it with: "
    'pip install "pyradiomics @ git+https://github.com/AIM-Harvard/pyradiomics.git" '
    "-- or use the native engine, which needs no pyradiomics: --engine rtools"
)


def pyradiomics_available() -> bool:
    """True if the optional ``radiomics`` (pyradiomics) package is importable."""
    import importlib.util

    try:
        return importlib.util.find_spec("radiomics") is not None
    except (ImportError, ValueError):
        return False


class RadiomicsExtractor:
    """Synchronous radiomics extractor wrapper around PyRadiomics.

    Usage:
        extractor = RadiomicsExtractor()
        result = extractor.run_extraction(job_id, manifest_path, job_dir, settings)
    """

    def run_extraction(
        self,
        job_id: UUID,
        manifest_path: Path,
        job_dir: Path,
        extraction_settings: Dict[str, Any],
        jobs: int = 1,
    ) -> Dict[str, Any]:
        """Run PyRadiomics extraction for all image/mask pairs in manifest.

        This is a blocking call intended to be run inside a ThreadPoolExecutor.
        Returns a result dict compatible with the previous worker implementation.
        """
        try:
            from radiomics import featureextractor  # type: ignore
        except Exception as e:  # pragma: no cover - environment dependent
            logger.error("PyRadiomics import failed: %s. %s", e, PYRADIOMICS_INSTALL_HINT)
            return {
                "features_uri": f"file://{job_dir.resolve()}/features.csv",
                "feature_count": 0,
                "status": "error",
                "error": f"PyRadiomics import failed: {e}. {PYRADIOMICS_INSTALL_HINT}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        # Default extractor params (kept consistent with previous implementation)
        extractor_params: Dict[str, Any] = {
            "binWidth": 25,
            "resampledPixelSpacing": None,
            "interpolator": "sitkBSpline",
            "verbose": False,
            "geometryTolerance": 1e-3,
            "correctMask": True,
        }

        # Ensure geometryTolerance numeric
        if "geometryTolerance" in extraction_settings:
            try:
                extraction_settings["geometryTolerance"] = float(
                    extraction_settings["geometryTolerance"]
                )
            except (ValueError, TypeError):
                pass

        extractor_params.update(extraction_settings or {})

        # image_types / feature_classes are qradiomics-level selectors, not
        # PyRadiomics constructor kwargs — pop them before building the extractor
        # and apply them explicitly afterwards.
        image_types = extractor_params.pop("image_types", ["Original"])
        feature_classes = extractor_params.pop("feature_classes", None)
        extractor_params.pop("resample_spacing_mm", None)  # rtools/pysera only (#36)

        try:
            extractor = _configure_extractor(
                featureextractor, extractor_params, image_types, feature_classes
            )
        except Exception as e:
            logger.error("Failed to initialize PyRadiomics extractor: %s", e)
            return {
                "features_uri": f"file://{job_dir.resolve()}/features.csv",
                "feature_count": 0,
                "status": "error",
                "error": f"Extractor init failed: {e}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        all_features: List[Dict[str, Any]] = []
        patients_processed = 0
        patients_failed = 0
        patients_skipped = 0

        # Read manifest rows up-front so we can decide between the sequential
        # in-process path (jobs=1, original semantics) and the parallel
        # process-pool path (jobs>1, ~jobs× wall-clock speedup on multi-core
        # boxes since PyRadiomics' .execute() is CPU-bound).
        rows: List[Dict[str, str]] = []
        with open(manifest_path, "r") as f:
            for row in csv.DictReader(f):
                rows.append(row)

        # Opt-in row key: a manifest with an ``object_id`` column keys every row
        # on (patient_id, object_id); without it nothing changes.
        keyed = has_object_id(rows)
        n_id_cols = 2 if keyed else 1

        if jobs <= 1:
            # Sequential path — preserved verbatim from the original
            # implementation so single-job behaviour is unchanged.
            for row in rows:
                patient_id = row.get("patient_id")
                object_id = row.get("object_id") if keyed else None
                label = row_label(patient_id, object_id)
                image_path = row.get("image_path")
                mask_path = row.get("mask_path")
                logger.info("Extracting features for %s", label)
                try:
                    if not mask_path or mask_path.strip() == "":
                        logger.warning(
                            "Skipping %s: no mask provided (radiomics requires a segmentation mask)",
                            label,
                        )
                        patients_skipped += 1
                        continue
                    feature_dict = _extract_one(
                        extractor, patient_id, image_path, mask_path, object_id
                    )
                    all_features.append(feature_dict)
                    patients_processed += 1
                    logger.info(
                        "Extracted %d features for %s", len(feature_dict) - n_id_cols, label
                    )
                except Exception as e:
                    logger.error("Failed to extract features for %s: %s", label, e)
                    patients_failed += 1
        else:
            # Parallel path. The extractor itself is pickleable (PyRadiomics
            # stores its config as plain attributes), and ProcessPoolExecutor
            # workers each instantiate their own through _worker_init so the
            # extractor doesn't get shared across processes (avoids GIL +
            # PyRadiomics' internal caches racing).
            init_args = (extractor_params, image_types, feature_classes)
            with ProcessPoolExecutor(
                max_workers=jobs, initializer=_worker_init, initargs=init_args
            ) as ex:
                future_to_pid: Dict[Any, str] = {}
                for row in rows:
                    patient_id = row.get("patient_id") or ""
                    object_id = (row.get("object_id") or "") if keyed else None
                    label = row_label(patient_id, object_id)
                    image_path = row.get("image_path") or ""
                    mask_path = row.get("mask_path") or ""
                    if not mask_path or mask_path.strip() == "":
                        logger.warning(
                            "Skipping %s: no mask provided",
                            label,
                        )
                        patients_skipped += 1
                        continue
                    extra = (object_id,) if keyed else ()
                    fut = ex.submit(_extract_one_worker, patient_id, image_path, mask_path, *extra)
                    future_to_pid[fut] = label

                for fut in as_completed(future_to_pid):
                    label = future_to_pid[fut]
                    try:
                        feature_dict = fut.result()
                        all_features.append(feature_dict)
                        patients_processed += 1
                        logger.info(
                            "Extracted %d features for %s",
                            len(feature_dict) - n_id_cols,
                            label,
                        )
                    except BrokenProcessPool:
                        # A worker killed mid-extraction (commonly the OS OOM
                        # killer on a large volume) poisons the whole pool:
                        # this future and every still-pending one raise
                        # BrokenProcessPool. Report per-patient and keep going
                        # instead of letting the pool exception propagate.
                        logger.error(
                            "Worker process died extracting %s (likely out of "
                            "memory) — re-run with fewer jobs (e.g. jobs=1)",
                            label,
                        )
                        patients_failed += 1
                    except Exception as e:
                        logger.error("Failed to extract features for %s: %s", label, e)
                        patients_failed += 1

        features_path = job_dir / "features.csv"
        if all_features:
            # Header is the UNION of every row's keys, not just the first
            # patient's: PyRadiomics can emit a different key set per case (e.g. a
            # degenerate/single-slice mask drops some 3D shape features), and a
            # first-patient-only header makes csv.DictWriter raise on the extras
            # (default extrasaction="raise"), discarding every already-extracted
            # result at the final write.
            fieldnames = union_fieldnames(all_features)
            with open(features_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
                writer.writeheader()
                writer.writerows(all_features)

            feature_count = len(fieldnames) - n_id_cols
        else:
            feature_count = 0
            with open(features_path, "w") as f:
                f.write("patient_id,object_id\n" if keyed else "patient_id\n")

        logger.info(
            "Extraction complete for job %s: %s patients, %s features, %s failed, %s skipped",
            job_id,
            patients_processed,
            feature_count,
            patients_failed,
            patients_skipped,
        )

        return {
            "features_uri": f"file://{features_path.resolve()}",
            "feature_count": feature_count,
            "patients_processed": patients_processed,
            "patients_failed": patients_failed,
            "patients_skipped": patients_skipped,
            "status": "extracted" if patients_processed > 0 else "error",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


def has_object_id(rows: List[Dict[str, Any]]) -> bool:
    """True when the manifest rows carry the opt-in ``object_id`` column."""
    return bool(rows) and "object_id" in rows[0]


def row_label(patient_id: Optional[str], object_id: Optional[str]) -> str:
    """Log label of one manifest row: the patient id, plus the object id if keyed."""
    return f"{patient_id}/{object_id}" if object_id is not None else str(patient_id)


def temp_key(patient_id: Optional[str], object_id: Optional[str]) -> str:
    """Filesystem-safe, collision-free temp-name part for one (patient_id, object_id) key.

    Plain concatenation collides ("a_b", "c") vs ("a", "b_c") and breaks on "/" in an id.
    """
    import hashlib

    return hashlib.blake2b(repr((patient_id, object_id)).encode(), digest_size=8).hexdigest()


def union_fieldnames(rows: List[Dict[str, Any]]) -> List[str]:
    """Ordered union of the keys across ``rows``.

    Preserves the first row's key order and appends any keys first seen in later
    rows. Used to build a CSV header that tolerates a heterogeneous key set
    across patients (see the note in ``RadiomicsExtractor.run_extraction``).
    """
    fieldnames: List[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    return fieldnames


def get_radiomics_extractor() -> RadiomicsExtractor:
    """Factory for a RadiomicsExtractor instance (lightweight).

    Callers may instantiate directly or use this factory.
    """
    return RadiomicsExtractor()


# ─── Module-level helpers (must be picklable for ProcessPoolExecutor) ───────
# These live at module scope so ProcessPoolExecutor can pickle them. Each
# worker process instantiates its own PyRadiomics extractor in _worker_init
# and reuses it across calls.

_WORKER_EXTRACTOR: Optional[Any] = None  # one per process


def _configure_extractor(
    featureextractor: Any,
    extractor_params: Dict[str, Any],
    image_types: List[str],
    feature_classes: Optional[List[str]] = None,
) -> Any:
    """Build a PyRadiomics extractor with the requested image types + classes.

    Only the listed image types are enabled. ``feature_classes`` (a pattern's
    ``feature_classes``) restricts extraction to those PyRadiomics classes when
    given; when None, PyRadiomics' default (all classes enabled) is kept. This is
    what makes ``qr extract -p <pattern>`` actually honour the pattern's declared
    feature classes instead of always emitting every class.
    """
    fx = featureextractor.RadiomicsFeatureExtractor(**extractor_params)
    fx.disableAllImageTypes()
    for img_type in image_types:
        fx.enableImageTypeByName(img_type)
    if feature_classes:
        fx.disableAllFeatures()
        for cls in feature_classes:
            fx.enableFeatureClassByName(cls)
    return fx


def _worker_init(
    extractor_params: Dict[str, Any],
    image_types: List[str],
    feature_classes: Optional[List[str]] = None,
) -> None:
    """ProcessPoolExecutor initializer — build a per-process extractor once."""
    global _WORKER_EXTRACTOR
    try:
        from radiomics import featureextractor  # type: ignore
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(PYRADIOMICS_INSTALL_HINT) from e

    _WORKER_EXTRACTOR = _configure_extractor(
        featureextractor, extractor_params, image_types, feature_classes
    )


def _extract_one_worker(
    patient_id: str, image_path: str, mask_path: str, object_id: Optional[str] = None
) -> Dict[str, Any]:
    """Single-patient extraction body executed inside a pool worker."""
    if _WORKER_EXTRACTOR is None:  # pragma: no cover
        raise RuntimeError("Worker extractor not initialised")
    return _extract_one(_WORKER_EXTRACTOR, patient_id, image_path, mask_path, object_id)


def _extract_one(
    extractor: Any,
    patient_id: Optional[str],
    image_path: Optional[str],
    mask_path: Optional[str],
    object_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run PyRadiomics on one (image, mask) pair and shape the row."""
    features = extractor.execute(image_path, mask_path)
    feature_dict: Dict[str, Any] = {"patient_id": patient_id}
    if object_id is not None:
        feature_dict["object_id"] = object_id
    for key, value in features.items():
        if key.startswith("diagnostics_"):
            continue
        if hasattr(value, "item"):
            try:
                value = value.item()
            except Exception:
                pass
        feature_dict[key] = value
    return feature_dict
