# Changelog

## v0.9.11 (2026-12-12)

No dependency changes; no files removed; the 5 shipped patterns and the `rtools`
default engine are unchanged.

- **Fixed:** `LogisticRegression` HPO grid in `qradiomics.classification.registry`
  now uses `l1_ratio` (`[1.0, 0.0]`) on `scikit-learn >= 1.10` (where `penalty` was
  removed) while keeping `penalty` on older `scikit-learn` versions.
- **Fixed:** PET DICOM reader (`read_pet_suv`) now projects `ImagePositionPatient`
  onto the canonicalized `ImageOrientationPatient` slice normal rather than assuming
  axial Z (#38). Handles sagittal, coronal, and oblique acquisition planes without
  zero-spacing crashes or Z-jitter ordering corruption, rejects non-parallel /
  rotating-MIP series with inconsistent `ImageOrientationPatient` across slices,
  guards missing/empty `SliceThickness`, and records `qc_warnings` on degenerate
  slice spacing fallback.

- **Added:** `qr extract --resample <mm>` (#36), opt-in for every engine. pyradiomics sets
  `resampledPixelSpacing` (flag wins over the pattern); rtools and pysera read a resampled copy
  (image BSpline or the pattern interpolator, mask nearest, resample only, no crop: cropping with
  `atomic.preprocess_pair` changed 78 of 97 rtools features on a synthetic case because it shifts
  the resample grid) written under the job dir and removed afterwards. `--resample 0` forces the
  native grid. The provenance sidecar records the applied spacing for any engine. Without the flag
  rtools/pysera output is unchanged (the pattern's `preprocessing.resample` never reaches them).
- **Fixed:** `qr preprocess` wrote uncompressed NRRD (#36); it now compresses (new
  `qradiomics.atomic.save_image`, compressed by default).
- **Fixed:** `qr extract -p` ignored a pattern's `preprocessing.resample` (#30). Its `spacing`
  (and `interpolator`/`interpolation`) now map to PyRadiomics `resampledPixelSpacing` /
  `interpolator` unless `feature_extraction.settings` already sets them, and the provenance
  sidecar `resampled_spacing_mm` reflects it. Only the pyradiomics engine takes the pattern's
  resample; rtools and pysera still run on the native grid unless `--resample` is given (#36;
  rtools prints a note naming the flag).
  **Re-extract:** results from the `nsclc_survival`, `standard_radiomics` and
  `survival_analysis` patterns that were labelled 1 mm were extracted on the native grid.
  The earlier line below saying the pyradiomics-only yaml settings "are applied by that engine"
  was false for `preprocessing.resample` (and for `config_ref`, which is still unused).
- **Fixed:** `compute_adaptive_focal_spacing` axis order (#35). The defaults were written z,y,x
  but indexed in SimpleITK x,y,z order, so CT-FM focal crops had z and x swapped (x resampled at
  0.5-3 mm, z at 0.25-1 mm). Defaults are now explicit `DEFAULT_FOCAL_RESAMPLE_MM_XYZ = (1, 1, 3)`,
  `DEFAULT_MIN_FOCAL_SPACING_MM_XYZ = (0.25, 0.25, 0.5)` and `DEFAULT_TARGET_ROI_VOXELS_XYZ =
  (64, 64, 32)` (the last had the same swap); the old names remain as deprecated aliases holding
  the corrected values. **Re-extract:** focal CT-FM features produced before this fix with the
  default spacings have z/x swapped.
- **Fixed:** provenance sidecar follow-ups (#34). `qr extract` removes the old sidecar before
  replacing `features.csv`, so a crash leaves none instead of a stale one. Multi-label masks run
  through pysera (which keeps every non-zero label, not the `==1` voxels the sidecar hashes) get
  `provenance_error="roi-rule-unverified:pysera"`. Error rows keep `image_path`/`mask_path`.
- **Added:** opt-in `object_id` row key for `qr extract` (#32). A manifest with an `object_id`
  column keys every row on (`patient_id`, `object_id`) in all engines, in the multi-engine merge
  and in the provenance sidecar; `features.csv` and the sidecar gain an `object_id` column after
  `patient_id`. Without the column the output is unchanged.
- **Added:** public `qradiomics.roi_hash` module with `roi_hash` and `source_roi_hash`
  (numpy and hashlib only), so xrad can import the hash definitions.
- **Deprecated:** `qradiomics.contract` is frozen; importing it emits a `FutureWarning`.
  The contract lives in xrad; removal at 1.0.0.
- **Changed:** new `qradiomics.roi_hash.roi_hash` binarizes and pins `<f8`; the deprecated
  `contract.roi_hash` is unchanged.

## v0.9.10 (2026-12-01)

No dependency changes; no files removed; the 5 shipped patterns and the `rtools`
default engine are unchanged.

- **Behaviour change: NSCLC-Cetuximab target ROI is now GTV-based, never PTV.**
  The cohort pipeline previously segmented the PTV; it now selects, per patient,
  the first matching tier of `GTV -> ITV/MIP GTV -> CTV`:
  1. exact `GTV`, then a primary-GTV variant (`GTV_Lung`, `GTV1`, `GTVprimary`, `GTVtumour`, ...);
  2. numbered duplicate GTVs (`GTV 2`/`GTV 3`, `gtv_1`, ...): the lowest-numbered one;
  3. 4DCT sets: the middle (50%) phase or the exhale GTV (an unordered exhale set falls
     through to ITV/CTV and is flagged `ambiguous_exhale`);
  4. `ITV` or a MIP GTV: the smaller volume wins when both exist;
  5. exact `CTV`.
  Composites (`Total Lung -GTV`), margin expressions, nodal and PET-only GTVs are never
  selected, and any name containing `PTV` is refused. Patients with no usable
  target are excluded and counted.
  - New `qradiomics.io.roi_select` (the selection rule) and `qradiomics.io.seg_label`
    (Slicer multi-segment `*.seg.nrrd` -> binary label NRRD, layers OR-ed; unsupported
    layouts are refused instead of being mis-indexed; needs the optional `pynrrd`).
  - New `pipelines/nsclc_cetuximab/select_roi.py`: writes an auditable per-patient
    `roi_manifest.csv` (`roi_used`, `tier`, `roi_volume_cc`, `flag`, piece volumes) and
    optionally `<pid>_target-label.nrrd`.
  - `qr convert from-manifest --roi 'GTV|ITV|CTV'` and `qr convert rtstruct
    --roi-candidates 'GTV|ITV|CTV'` accept a tier list (same rule, ITV vs MIP GTV
    decided by voxel volume); a PTV passed as `--roi`/candidate, or an RTSTRUCT whose
    first ROI is a PTV under `default-first`, now raises an error. With a tier list,
    `from-manifest` names the masks `<pid>_target-label.nrrd`.
  - `pipelines/nsclc_cetuximab/{plan.json,prefect_flow.py}`, `pipelines/_build.sh`,
    `examples/nsclc_cetuximab_survival.sh` (`ROI_CANDIDATES` replaces `ROI`; masks are
    named `<pid>_target-label.nrrd`) and `examples/README.md` use the GTV rule.
    Existing scripts that set `ROI=PTV` no longer work by design.
  - `nsclc-survival` template description now states the ITV/CTV substitute.
- **Reproducibility report refreshed** (`reports/reproducibility.md`): the Lung1 ->
  NSCLC-Cetuximab transfer is re-run on the GTV-based ROI (c-index 0.554, 95% CI
  [0.519, 0.590], n=459) and Lung1 internal CV is 0.579 +/- 0.028 (n=419). The
  Aerts-2014 comparison numbers that were not evaluated in that paper are removed;
  the earlier PTV-based runs are labelled superseded. Feature values from the
  superseded PTV runs are not comparable to the new GTV-based ones.
- Repository metadata: added `CITATION.cff` (GitHub "Cite this repository" / Zenodo)
  and replaced the static version badge in the README with live PyPI version and
  download badges.
- Maintenance, no behaviour change: black/isort/flake8 formatting across
  `qradiomics/` and `tests/`; `pandas` import under `TYPE_CHECKING` in
  `qradiomics.contract`.

## v0.9.9 (2026-11-14)

- **Behaviour change: `rtools` is now the default extraction engine everywhere** (#28).
  pyradiomics cannot be installed from PyPI on Python 3.10+, so a plain
  `pip install qradiomics` failed on the first `qr extract`. `qr extract` without
  `--engine` now runs the native `rtools` engine, and so do all shipped defaults:
  - `qradiomics.extractor_registry.DEFAULT_ENGINE`, `FeatureExtractionConfig.extractor`
    and `pattern_schema.yaml` default to `rtools`.
  - The 5 shipped patterns (`ct-default`, `pet-default`, `nsclc-survival`,
    `standard-radiomics`, `survival-analysis`) now set `extractor: rtools`.
  - `pipelines/{acrin_heart,lidc_idri,lung1,nsclc_cetuximab}/plan.json` and
    `nf-modules/cohorts/*.json` set `"engine": "rtools"`; `qr workflow plan --engine`
    and the template `engine` parameters default to the pattern's extractor (rtools).
  - `pipelines/common/engine_extract.extract_features_multi` (LIDC scripts) routes
    `engine=None` through the registry (rtools); only `engine="pyradiomics"` calls
    `qradiomics.atomic.extract_features`. `pipelines/run_cohort_nf.sh` and the
    `examples/*.sh` scripts take an `ENGINE` variable (default `rtools`).
  - `qradiomics.atomic.extract_features` is unchanged: an explicit pyradiomics
    primitive that no CLI or workflow default path routes to.
- **What rtools does not reproduce.** rtools computes Original-image 2D/3D intensity,
  shape and GLCM/GLRLM features (97 per patient, radiomics-tools feature names). It
  does not compute filtered images (LoG, Wavelet, Square, SquareRoot, Logarithm,
  Exponential, Gradient, LBP) or the GLSZM/GLDM/NGTDM classes, does not apply
  pyradiomics settings (`binWidth`, resampling, `normalize`, `preCrop`, a params YAML)
  or the pattern's `image_types` / `feature_classes`, and does not emit `original_*` /
  `wavelet-*` feature names. Feature values differ from pyradiomics even for
  overlapping classes, so do not mix features from the two engines in one analysis.
  `qr extract` prints a note on stderr when rtools ignores pattern settings.
- **Keeping the old pyradiomics behaviour** is one flag: `qr extract ... --engine
  pyradiomics` (install it first:
  `pip install "pyradiomics @ git+https://github.com/AIM-Harvard/pyradiomics.git"`).
  The pyradiomics-only settings stay in the shipped patterns and
  `qradiomics/data/pyradiomics/*.yaml` and are applied by that engine. Examples:
  Aerts / Lung1 (`qr extract -p nsclc-survival --engine pyradiomics`, ~1130
  features), the 1409-feature `ct-default` set, and the LIDC paper reproductions
  (`extract_features.py --engine pyradiomics`). For the cohort plans set
  `"engine": "pyradiomics"` in the plan `vars` or regenerate with
  `qr workflow plan --engine pyradiomics`; for the examples and
  `run_cohort_nf.sh` set `ENGINE=pyradiomics`.
- If pyradiomics is requested (by `--engine` or by a pattern) but not installed,
  `qr extract` now stops up front with the git install command and a suggestion to
  use `--engine rtools`.
- **Colab notebooks** (#28): `examples/ibsi1_phantom_colab.ipynb` (IBSI-1 digital phantom)
  and `examples/lung1_survival_colab.ipynb` (TCIA NSCLC-Radiomics subset) run in Google
  Colab with `pip install qradiomics` only; `examples/README.md` links them and the
  agent-driven nexus.lite demo notebook.
- **Agent skill refresh**: `.claude/skills/qradiomics` and `.agents/skills/qradiomics`
  describe the rtools-default workflow (PyRadiomics optional).

## v0.9.8 (2026-11-14)

- **Generic Nextflow backend for `qr workflow run`** (#24, #25):
  `qr workflow run <plan> --executor nextflow` runs any plan through one
  packaged pipeline, `qradiomics/nf/main.nf` (+ `nextflow.config`; needs
  `nextflow` and Java 17+).
  - Plan steps carry a `fanout` (`null` / `"case"` / `"pair"`); processes are
    `QR_PRE` -> `QR_CASE` -> `QR_PAIR` -> `QR_POST`, each task being the plan's
    own `qr ...` command lines, so `-resume` caches on the exact commands.
  - Run reports (trace, report, timeline, dag) are written to
    `<outdir>/pipeline_info/`; per-pair provenance to `<outdir>/prov/`.
  - Failure policy and containers: `--on-error`, `--max-forks`,
    `--container <digest-pinned image>`, `--profile local|slurm`.
  - `qr extract --case` per-case fan-out; `qr workflow plan -t rt_pair_radiomics`.
  - The generated per-cohort `pipelines/*/main.nf` files and
    `nf-modules/workflows/*.nf` were removed; every cohort runs through the
    single entry point above. `qr workflow scaffold -e nextflow|prefect` is
    deprecated. The default executor stays `inline`.
  - Note: the plan entry point (#25) is only partly done. Plans for the
    HeartToxicity, LADC and MSKLung cohorts are follow-up work.
- **Pair manifest contract** (`qradiomics.pairs`): one row per (image, label)
  pair, `.parquet` (preferred) or `.csv`, with a shared reader used by
  `convert`, `preprocess`, `extract` (`--only`, `--only-case`) and
  `results merge` (`--pairs`, `--coverage` coverage table).
  New command `qr select validate` checks a pair manifest.
- **Dependencies**: `pandas` (`>=1.5,<3.0`) and `pyarrow` (`>=14.0`) are now
  core dependencies, since parquet pair manifests are read by core `qr`
  commands. A clear error is raised when no parquet engine is available.
- **Behaviour change: spiculation default output** (`qradiomics.shape.spiculation`):
  `spherical_parameterization` now implements the Nadeem 2017 / Choi 2021
  conformalized-MCF (cMCF) parameterization by default, replacing the previous
  1-ring neighbour-averaging relaxation (200 iterations), and
  `spiculation_from_voxel` defaults to `n_param_iter=12`
  (was 200). Spiculation features therefore differ from v0.9.7 for the same
  input. Example, default arguments on `phantoms.soft_lung_cancer_spiculated()`:
  `Np` 49 -> 3, `Na` 6 -> 3, `Nl` 43 -> 0, `s1` -0.610 -> -3.210,
  `s2` 1.212 -> 3.605. `SpiculationFeatures` also gains `spic_a`, `spic_b` and
  `roundness`. Opt-in extras (`mobius_center`, `yamabe_refine`, `yamabe_flip`,
  `sphere_kwargs`) leave the default path unchanged. Also carried from dev:
  `pre_crop` / `pad_distance` in `atomic.features` and a single-thread worker
  guard for `pipelines/common/parallel.py`. Features computed with v0.9.7
  should not be mixed with v0.9.8 spiculation features.
- Docs: `reports/rtools_port_speed_benchmark.md` (native rtools port speed).
- Tests: `tests/test_pairs.py`, `tests/test_pair_commands.py`,
  `tests/test_workflow_nextflow.py`.


## v0.9.7 (2026-11-04)

- **Native Python `rtools` engine** (`qradiomics.feature.rtools`): a port of the
  legacy radiomics-tools C++ `FeatureExtraction` binary (numpy + scipy;
  SimpleITK for image I/O only). Output matches the binary's printed values;
  neither ITK Python nor the compiled binary is required.
  - `qr extract --engine rtools` now uses the native port by default.
  - `rtools_backend="cxx"` keeps the legacy binary for parity checks.
  - `rtools_ibsi=True` selects an opt-in IBSI-1 profile
    (`rtools_ibsi_bin_width` / `rtools_ibsi_bin_number`), verified against the
    IBSI-1 digital phantom (`tests/fixtures/ibsi1_digital_phantom.json`).
- Tests: `tests/test_rtools_ibsi.py`, `tests/test_rtools_parity.py`.
