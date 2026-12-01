# NSCLC-Cetuximab — TCIA → survival prediction

End-to-end pipeline for the RTOG-0617 cetuximab arm. Same shape as
`lung1/` with a GTV-based contour. ROI rule per patient (first matching tier wins;
PTV is never used; patients with no usable GTV/ITV/CTV are excluded and counted):

1. exact `GTV`, then a primary-GTV variant (`GTV_Lung`, `GTV1`, `GTVprimary`, `GTVtumour`, ...);
2. numbered duplicate GTV contours (`GTV 2`/`GTV 3`, `GTV #1`/`GTV #2`, `gtv_1`..): the
   LOWEST-numbered one. The intent is the largest contour (the main tumour), which is
   usually drawn first, so lowest number is the rule; `roi_manifest.csv` records every
   piece volume and sets `lowest_not_largest=1` where the lowest is not the largest, for review;
3. 4DCT patients: the middle (50%) phase or exhale: `GTV00..GTV90` -> `GTV50`, `GTV_0..GTV_9` -> `GTV_5`,
   exp/insp naming (or a phase set without a 50% member) -> the exhale GTV. Several exhale-like
   contours: the lowest-numbered one (`gtv4 - exp` over `gtv5 - exp2`); unnumbered or tied sets are not
   guessed, they fall through to ITV/CTV and get `flag=ambiguous_exhale`. `phase_path` in the manifest
   records which path was taken;
4. `ITV` or a MIP GTV: when both exist the smaller volume wins (the only volume comparison),
   when only one exists it is used; across target types the smaller one is preferred,
   hence GTV, then ITV/MIP GTV, then CTV;
5. exact `CTV`.

Selection lives in `qradiomics/io/roi_select.py`; `select_roi.py` writes the auditable
per-patient `roi_manifest.csv` (with an informational `roi_volume_cc`) and, given a label
directory, `<pid>_target-label.nrrd` via `qradiomics/io/seg_label.py`. Counts: see
`reports/reproducibility.md`. For the RTSTRUCT path use
`qr convert from-manifest --roi 'GTV|ITV|CTV'` (same tiers via `select_target_roi`; PTV refused).

- TCIA collection: https://www.cancerimagingarchive.net/collection/nsclc-cetuximab/
- N: ~490 patients (DICOM CT + RTSTRUCT; GTV, else ITV/CTV)
- Pattern: `nsclc-survival`

> **Engine.** `plan.json` sets `"engine": "rtools"` (native, ~97 Original-image
> features per patient). The pattern's LoG/Wavelet/Square/SquareRoot/Logarithm image
> types (the ~1130-feature Aerts set, as for `lung1/`) apply only with
> `"engine": "pyradiomics"` in the plan's `vars` (needs
> `pip install "pyradiomics @ git+https://github.com/AIM-Harvard/pyradiomics.git"`).
- Clinical columns expected: `patient_id`, `OS_days`, `OS_event` (or your equivalents — adjust `plan.json`)

See `../lung1/README.md` for the canonical TCIA→ML pattern; this
pipeline is identical with `--collection NSCLC-Cetuximab --roi "GTV|ITV|CTV"`.
