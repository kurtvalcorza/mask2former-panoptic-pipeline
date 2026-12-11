# Release verification

`tutorials/mask2former_panoptic_colab.ipynb` (`TASK-INFERENCE`) and
`tutorials/mask2former_panoptic_finetune_colab.ipynb` (`E2E`), both **standalone** carriers, are
**release candidates** until the exact notebook revision has executed top-to-bottom in a clean
supported runtime. Unit tests, JSON validation, code-cell compilation, the generator parity checks
and `tools/validate_release_assets.py` are necessary checks but are **not** runtime evidence under
DIMER Notebook Specification 2.0. This file is the durable release-gate record for both notebooks.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no
  persisted outputs or execution counts; no unresolved placeholder markers; every code cell
  is preceded by an explanatory markdown cell;
- exactly two tutorial notebooks, each named in `tutorials/README.md` with its profile, the
  notebook-spec version and the standalone carrier; `metadata.dimer` declares that profile, spec
  `2.0`, a pedagogical mode, `standalone: true` and `generated_from` (repository, revision, module
  SHA-256, generator);
- the standalone carrier (ST1–ST6, PAR1–PAR3): no clone, repository install or repository import on
  the primary path; exactly two cells tagged `embedded_module`, equal to
  `src/mask2former_panoptic_pipeline/samples.py` and `pipeline.py` after the generator's documented
  rewrites, in dependency order; the inline `MANIFEST` equal to the committed snapshot manifest and
  the inline `PINS` equal to the `pyproject.toml` runtime pins; each notebook byte-identical (on LF)
  to `tools/build_notebook.py` output for its recorded revision; for both notebooks (generator /2.2
  `isolated_runtime`) exactly two leading kernel cells that build, or reuse by lock digest, a hash-locked
  uv environment from `tutorials/requirements-colab.lock.txt` (carried lock equal to the file and to its
  SHA-256) and route every later cell to it (no in-kernel install, no learner-facing restart
  instruction); `NOTEBOOK_SOURCE` recorded in exports;
- `MODEL_ID`/`MODEL_REVISION` are bound only in the carried module cell (and repeated in the inline
  manifest, which the notebook asserts against the module before fetching), the revision is a 40-hex
  immutable commit, and the same identity string appears in `README.md`, `MODEL_CARD.md`, and
  `docs/WEIGHTS.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `Mask2FormerPanopticPipeline.from_pretrained(weights_dir=...)`, `synthetic_scene`, `validate_inputs`,
  `segment`, `evaluation_report`; for the `E2E` notebook `shape_dataset`, `validate_dataset`,
  `split_records`, the re-headed `from_pretrained(weights_dir=WEIGHTS_DIR, class_names=…)`,
  `evaluate`, `panoptic_quality`, `finetune`, `save_artifact`, `load_artifact`, the identical-score
  and pixel-agreement assertions and the tampered-artifact refusal), the ceiling print, the exports,
  the digest-pinned public photograph, the learner-facing statements (uncalibrated softmax scores,
  void, class-agnostic PQ on the drawn scene, `not-measurable` without a reference, training loss as
  optimisation evidence only, frozen backbone, sample metric not a benchmark) and the gated-off BYOD
  defaults listed in the validator; forbidden patterns (credential-in-URL, any `git clone` /
  `github.com/kurtvalcorza` / repository import on the primary path, a mutable `revision='main'`,
  direct `from transformers import` / `Mask2FormerForUniversalSegmentation` / `AutoImageProcessor` /
  `post_process_panoptic_segmentation` / `torch.optim.` / `.backward()` / `save_pretrained(` /
  `from huggingface_hub import` use **outside the carried module cells**, `trust_remote_code=True`,
  `pickle.load`, `torch.load(`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no
  document makes an unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, required heading order, and
  immutable provenance.

CI also installs the pinned CPU-only torch wheel plus `transformers`, `safetensors`, `numpy` and
`pillow`, runs `ruff check src tests tools`, `tools/build_notebook.py --check` for both templates, and
the offline unit suite (`tests/test_pipeline.py`, `tests/test_role_helpers.py`,
`tests/test_import_boundary.py`, `tests/test_notebook_parity.py`, `tests/test_finetune_parity.py`;
fabricated decoder outputs, no weights). These are source/provenance and unit checks. They are **not**
execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU runtime (CUDA used automatically when present) | The runtime the tutorials are written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel | Kaggle CPU or T4 kernel, Python 3.12 image | Reproducible clean-room executor of the same class; the notebook is pushed verbatim plus one leading shim cell that provides `google.colab` and chdirs to a scratch directory (**no repository checkout is needed — the notebooks are standalone**) |
| Local Windows-venv harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim, `CUDA_VISIBLE_DEVICES=-1` | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and not promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU (or CUDA) runtime (Colab, or the Kaggle
   executor above) with **no repository checkout** and a clean model cache;
3. run the notebook top-to-bottom without editing implementation cells (form parameters at their
   defaults for the sample path: `USE_BYOD = False` and the three thresholds at 0.5 / 0.8 / 0.5 for the
   `TASK-INFERENCE` notebook; `N_IMAGES = 24`, `DATASET_SEED = 0`, `EPOCHS = 6`, `HOLDOUT = 0.25`,
   `SEED = 0`, `LEARNING_RATE = 1e-4`, `BATCH_SIZE = 2`, `FREEZE_BACKBONE = True`, `NEW_DATA_SEED = 123`,
   `USE_BYOD_IMAGE = False`, `USE_BYOD_DATASET = False` for the `E2E` notebook);
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded
   in `metadata.dimer.generated_from` and that the installed core package versions equal the inline
   `PINS` (= `pyproject.toml`);
5. verify every default-path stage completes:
   - pinned runtime installed from the inline `PINS` with no GitHub access;
   - the two carried module cells execute (defining `synthetic_scene`, `shape_dataset`,
     `validate_dataset`, `split_records`, `Mask2FormerPanopticPipeline`, `validate_inputs`,
     `evaluation_report`, `panoptic_quality`, `verify_snapshot`, `stage_missing_files`) with no import
     of the repository package;
   - pinned `facebook/mask2former-swin-tiny-coco-panoptic` acquisition at the immutable revision through
     the carried module: the inline `MANIFEST` is asserted against the module identity and written to
     `weights/mask2former-swin-tiny-coco-panoptic/`, `stage_missing_files(WEIGHTS_DIR, allow_download=True)`
     reports all 4 manifest entries on a clean runtime, `verify_snapshot` returns its summary dict, and
     `from_pretrained(weights_dir=WEIGHTS_DIR)` loads from the verified directory with no further Hub
     access (any download in the logs after staging is a finding);
   - **`TASK-INFERENCE`:** the drawn 640×480 scene with its region map and RGB SHA-256 printed and the
     ceilings surfaced; `validate_inputs` writes `outputs/mask2former_panoptic_input_manifest.json`
     (verdict `accepted`, one recorded rejection finding from the threshold probe); `segment` returning a
     map at 640×480 — record the segments (the card-pass CPU smoke gave one `stop sign` at 0.601 over
     8.3 % with 91.7 % void; a materially different result is a finding to record, not a failure by
     itself, because no metric is asserted — kernels differ across devices) and the blank/noise probes;
     the public photograph fetched with a matching digest and segmented (the smoke gave two `cat`, two
     `remote`, one `couch`, 4.9 % void); `evaluation_report` writes
     `outputs/mask2former_panoptic_evaluation_report.json` with verdict `sample-sanity` (class-agnostic
     `pq` / `sq` / `rq`, match counts) and `outputs/mask2former_panoptic_photo_evaluation_report.json`
     with verdict `not-measurable`; `outputs/mask2former_panoptic_result.json`, the two 16-bit
     segmentation PNGs and the two overlay PNGs written with `NOTEBOOK_SOURCE`, model revision, model
     licence, runtime versions and device;
   - **`E2E`:** the COCO observation on the drawn scene; `validate_dataset` writes
     `outputs/mask2former_panoptic_finetune_dataset_manifest.json` (verdict `accepted`, 24 records,
     one recorded rejection finding from the unassigned-pixel probe); the 18/6 split; the re-headed
     pipeline reporting `class_predictor.bias`, `class_predictor.weight` and `criterion.empty_weight`
     as re-initialised; baseline PQ and the trivial all-`sky` PQ; `finetune` completing 54 steps with a
     decreasing mean epoch loss (33.7 → 6.8 in the smoke; the loss is optimisation evidence only);
     held-out PQ recorded beside the baselines (the smoke gave 0.866; a materially different value on
     another device is a finding to record); four new-seed scenes segmented and scored; `save_artifact`
     writing `outputs/mask2former-panoptic-adapted/` (config, safetensors, processor config, manifest);
     `load_artifact` reproducing the held-out PQ exactly and the first held-out map pixel for pixel; the
     tampered artifact refused; `outputs/mask2former_panoptic_finetune_evaluation_report.json` and
     `outputs/mask2former_panoptic_finetune_result.json` written with provenance;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device),
   model identifier and immutable revision, whether the model cache was clean, outcome, produced
   outputs, and any warning or applicable `SHOULD` deviation in the table below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release.

## Recorded executions

Notebook identity is the Git blob id of the notebook file (verify with
`git rev-parse <commit>:tutorials/<notebook>`). Wall times, when recorded, are the sum of per-cell
times reported by the executor and include installs and the model download; they are measurements
for the stated runtime, not general estimates.

### Local pre-flight evidence (not a supported runtime)

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-18 | notebook blob `1b0645e8806a` (commit `25f8fdb`, generated at `9dc0dc7`; `NOTEBOOK_SOURCE.repository_revision` = `9dc0dc7…`) | Local Windows-venv harness (`run_nb_local.py`: nbclient 0.11.0, fresh `python3` kernel, `CUDA_VISIBLE_DEVICES=-1`, `DIMER_NOTEBOOK_CI_PREINSTALLED=1`), Python 3.12.10, torch 2.14.0+cu130, transformers 4.57.6 | Default synthetic path, all 10 code cells: pinned install skipped (pre-installed), `stage_missing_files` fetched all 4 manifest entries (190 MB) from the Hub cache at the pinned revision into the empty scratch `weights/`, `verify_snapshot` PASS (4 files), no further download in the log, `segment` on the drawn scene in 0.7 s → one `stop sign` at 0.601 over 8.3 %, void 91.7 %; blank → `sky-other-merged` 0.798 (100 %), noise → `sky-other-merged` (94.9 %); public photograph fetched with the pinned digest → two `cat` (0.998, 0.997), two `remote` (0.994, 0.953), `couch` 0.811, void 4.9 %; `evaluation_report` `sample-sanity` class-agnostic PQ 0.33 (1 TP, 4 FN) on the scene and `not-measurable` on the photograph — identical to the smoke run; 8 outputs written (JSON ×4, two 16-bit segmentation PNGs, two overlays) | 55.3 s | PASS — pre-flight only; not promotion evidence |
| 2026-09-18 | notebook blob `baa9ab413435` (commit `25f8fdb`, generated at `9dc0dc7`; `NOTEBOOK_SOURCE.repository_revision` = `9dc0dc7…`) | Local Windows-venv harness (as above) | Default adaptation path, all 13 code cells: staging and verification as above; COCO observation on the drawn scene; `validate_dataset` accepted 24 records (one recorded rejection finding); 18/6 split (seed 0); re-head reported `class_predictor.bias`, `class_predictor.weight`, `criterion.empty_weight`; baseline PQ 0.0, trivial all-`sky` PQ 0.103; `finetune` 54 steps in 118.2 s (mean epoch loss 33.7 → 6.8); adapted held-out PQ 0.866 (SQ 0.938, RQ 0.911), new-seed scenes PQ 0.952; `save_artifact` 3 files / 189,998,883 bytes; `load_artifact` reproduced PQ 0.866 exactly with pixel agreement 1.0; tampered manifest refused; dataset manifest, evaluation report and result JSON written | 170.4 s | PASS — pre-flight only; not promotion evidence |

### Manual clean-runtime evidence

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-18 | `9498ad0` / `1b0645e8806a` | Kaggle CPU (`kurtvalcorza/dimer-nb2-mask2former-panoptic` v1; image `gcr.io/kaggle-images/python`, Python 3.12.13, image torch 2.10.0+cpu / transformers 5.0.0 / numpy 2.0.2 before the pinned install; executor `runner.py`, nbclient in a fresh `python3` kernel; no repository checkout, clean model cache) | Default sample path: pinned install replaced numpy 2.0.2 → 2.5.3, the notebook's own guard stopped pass 1 at the install cell with a restart instruction (198.5 s) and the executor restarted the kernel and reran from the top (pass 2, 67.1 s); `stage_missing_files` fetched all 4 manifest entries (190 MB) from the Hub at the pinned revision; runtime torch 2.14.0+cu130 / transformers 4.57.6 on `cpu`; drawn scene → one `stop sign` 0.601 over 8.3 %, void 91.7 %, `sample-sanity` class-agnostic PQ 0.33; blank → `sky-other-merged` 0.798 (100 %), noise → 0.572 (94.9 %); public photograph digest matched → two `cat` (0.998, 0.997), two `remote` (0.994, 0.953), `couch` 0.811, void 4.9 %, `not-measurable`; 8 outputs written | 265.7 s | **Completed only after a manual restart** — pass 1 failed at the install cell; pass 2 ran 10/10 code cells after the executor restarted the kernel, with results identical to the local pre-flight. Restart-assisted, so it is not a one-pass Run all (RUN1 not met); it covers blob `1b0645e8806a` only, which the isolated-environment notebook (review M2P, 2026-10-06) replaces |
| 2026-09-18 | `9498ad0` / `baa9ab413435` | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-mask2former-panoptic-finetune` v1, pushed with `--accelerator NvidiaTeslaT4`; T4 15360 MiB, driver 580.159.04; image torch 2.10.0+cu128; same executor, no checkout, clean cache) | Default adaptation path: install pass 181.5 s → restart guard → pass 2 77.1 s; 4 manifest entries staged; runtime torch 2.14.0+cu130 / transformers 4.57.6 on `cuda:0`, float32; dataset manifest accepted (24 records, 1 rejection finding); 18/6 split; re-head reported the three expected tensors; baseline PQ 0.0, trivial all-`sky` PQ 0.103; `finetune` 54 steps in 16.2 s (mean epoch loss 33.6 → 6.7); adapted held-out PQ 0.866 (per class sky 0.998, ground 0.999, disc 0.951, box 0.397, triangle 0.986 — the CUDA head initialisation and kernels moved the per-class numbers relative to the CPU pre-flight while the mean stayed within 0.001); new-seed scenes PQ 0.954; `save_artifact` 3 files / 189,996,737 bytes; `load_artifact` reproduced PQ 0.866 exactly with pixel agreement 1.0; tampered manifest refused | 258.6 s | **Completed only after a manual restart** — pass 1 failed at the install cell's restart guard (`cuda-bindings` and `numpy` had been replaced under loaded modules); pass 2 ran 13/13 code cells after the executor restarted the kernel. Restart-assisted, so it is not a one-pass Run all (RUN1 not met; review M2F-M1); it covers blob `baa9ab413435` only, which the isolated-environment notebook (fleet sweep SWP-R, 2026-10-05; review M2F fixes, 2026-10-07) replaces |

### Hosted Colab CLI runs (isolated environment)

Executor: Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (`colab exec -f` on a new session; the
notebook fetched byte-exact from GitHub raw content at the full commit SHA and its blob checked before the VM was
allocated). This is not a browser Run all: forms are not rendered, no execution counts are written (cell order is
evidenced by `exec.log` "Executing cell k/N"), and the upload/BYOD and activity journeys were not exercised.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-10-06 | `fe62ef4` / `0ae808e38df7` | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 | Default sample path: isolated env built from the 47-package lock; Section 3 model cell raised `ImportError: Mask2FormerLoss requires the scipy library` (the lock had no scipy); later cells failed with consequential `NameError`s | 90.1 s | **FAILED** — 7/13 code cells clean; no restart needed; fixed by locking `scipy==1.18.1` (`cd171da`). Evidence kept outside the repository (relay ledger) |
| 2026-10-07 | `d124c0f` (merge of PR #7) / `d2aa5071ba92` (`generated_from` = `fe62ef4…`, equal to `NOTEBOOK_SOURCE.repository_revision`) | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 | Default sample path, thresholds 0.5 / 0.8 / 0.5, `USE_BYOD = False`: isolated env (48 locked packages, Python 3.12.12, built in 56 s; kernel Python 3.13.15); torch 2.14.0+cu130 / transformers 4.57.6 on `cuda:0`; `stage_missing_files` fetched all 4 manifest entries (190,138,785 bytes) at `df6b114…`, `verify_snapshot` 4 files; input manifest `accepted` with one rejected threshold probe; drawn scene → one `stop sign` 0.601 over 8.3 %, void 0.917 (segment 2.31 s); blank → `sky-other-merged` 0.798 (100 %), noise → 0.572 (94.9 %); public photograph digest matched → two `cat` (0.998, 0.997), two `remote` (0.994, 0.953), `couch` 0.811, void 0.049, `not-measurable`; `sample-sanity` class-agnostic PQ 0.3304 / SQ 0.9912 / RQ 0.3333 (1 TP, 4 FN); 8 outputs written. Code cells 4–5 (carried modules) print nothing by design | 96.4 s | **PASSED** — 13/13 code cells in one pass, no restart, 0 error outputs; code-cell sources identical to the blob; every number equals the offline check and the 2026-09-18 runs. Evidence: `docs/execution-evidence/2026-10-07/` — `mask2former_panoptic_colab_d124c0f_colab-cli-t4.ipynb` (SHA-256 `282f32f2c769eb1f9ad81d45d3c5671da7c15e016b58f4d52be6b977b2c3bb9c`), `run_summary.json` (`d6a1d4c7a66ffcd0aa76fa23c3ad48b321a897bf36ec69c8d9b149fabbf4a105`), `exec.log` (`83b950747bd471c3ae66aae91b42186c22683af303b13c2b02b9b9098087a25a`) |
| 2026-10-07 | `e5804e0` (merge of `origin/main` into PR #9) / `408a1aba97eb` (`TASK-INFERENCE`, generator /2.2) | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (session `suite-mask2former-e5804e0-c916`) | Default sample path, thresholds 0.5 / 0.8 / 0.5, `USE_BYOD = False`: isolated env (48 locked packages, Python 3.12.12, built in 66 s, `reused: False`; kernel Python 3.13.15); worker routed (`worker_reused: False`); torch 2.14.0+cu130 / transformers 4.57.6 on `cuda:0`; all 4 manifest files (190,138,785 bytes) fetched and verified at `df6b114…`; drawn scene → one `stop sign` 0.601 over 8.3 %, void 0.917 (segment 1.85 s); blank → `sky-other-merged` 0.798, noise → 0.572; public photograph digest matched → two `cat` (0.998, 0.997), two `remote` (0.994, 0.953), `couch` 0.811, void 0.049; `sample-sanity` PQ 0.3304; 8 outputs written. Code cells 4–5 (carried modules) print nothing by design | 108.6 s | **PASSED** — 13/13 code cells in one pass, no restart, 0 error outputs; code-cell sources identical to the blob; every worked-answer number equals the notebook's. Evidence: `docs/execution-evidence/2026-10-07-e5804e0/inference/` — `mask2former_panoptic_colab_e5804e0_colab-cli-t4.ipynb` (SHA-256 `c41134222e9fcddfd1dd9e3c7ac0634b1b5374c9a30cc66b68a5db8767dfc37a`), `run_summary.json` (`76a586c0c62060ab84fb2f979360f3f0b85bc60a73537331e63cc68c281b1509`), `exec.log` (`ba8bc4bd69b7b99ee8f4a8cd2e44d77b896d512eccd1bc82ed8822ac8a74e56d`) |
| 2026-10-07 | `e5804e0` (merge of `origin/main` into PR #9) / `88249847d8bc` (`E2E`, generator /2.2) | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (session `suite-mask2former-e5804e0-51f6`) | Default adaptation path, `USE_BYOD_IMAGE = False`, `USE_BYOD_DATASET = False`, `EPOCHS = 6`: isolated env (48 locked packages, Python 3.12.12, built in 58 s); torch 2.14.0+cu130 on `cuda:0`; COCO checkpoint on the drawn scene → one `stop sign` 0.601 over 8.3 %, void 0.917; dataset 24 records `accepted`, unassigned-pixel probe `rejected`; split 18/6; re-headed baseline PQ 0.0, trivial all-`sky` PQ 0.1032, horizon-split PQ 0.3184; fine-tune 54 steps in 15.9 s, mean epoch loss 33.588 → 6.400; held-out PQ 0.9264 (SQ 0.9747, RQ 0.9492; sky 0.998, ground 0.999, triangle 0.983, box 0.842, disc 0.809); new-seed scenes PQ 0.9093 (4 images); export + cold reload PQ 0.926413 identical, pixel agreement 1.0, tampered artifact refused; 4 outputs written. Code cells 4–5 (carried modules) print nothing by design | 119.5 s | **PASSED** — 15/15 code cells in one pass, no restart, 0 error outputs; code-cell sources identical to the blob. The held-out numbers differ from the notebook's worked answers, which quote the 2026-09-18 Kaggle T4 run of the older blob `baa9ab413435` (PQ 0.866, `box` 0.397 weakest, new-seed PQ 0.954): here PQ is 0.9264 and `disc` (0.809), not `box` (0.842), is the weakest class. Evidence: `docs/execution-evidence/2026-10-07-e5804e0/finetune/` — `mask2former_panoptic_finetune_colab_e5804e0_colab-cli-t4.ipynb` (SHA-256 `01cfdeca9b183f68b221feb07f46b29c9a1120b668d5c40c47a6223a5ad32855`), `run_summary.json` (`7d487e5a8dab8b332322eac268b0e175c2ed86d532fd3ce3a0c1e65d8ddf8564`), `exec.log` (`7cb4688f34c1ed5b785a047fc48bdda178606b266da3691ae2e441d694450346`) |
| 2026-10-25 | `a7506f9` (PR #11 head) / `6a8423eaa65f` (`E2E`, tier C wording fixes) | Colab CLI sequential execution, fresh Colab Tesla T4 (session `suite-mask2former-a7506f9-51f6`) | Default adaptation path, no overrides, `USE_BYOD_IMAGE = False`, `USE_BYOD_DATASET = False`: torch on `cuda:0`; all 4 manifest files (190,138,785 bytes) fetched and verified at `df6b114…`; COCO checkpoint on the drawn scene → `stop sign` 0.601; split 18/6 (76 / 26 instances); re-headed baseline PQ 0.0, trivial all-`sky` PQ 0.1032, horizon-split PQ 0.3184; fine-tune 54 steps, mean epoch loss 33.588 → 6.659; held-out PQ 0.9625 (SQ 0.9906, RQ 0.9714; sky 0.998, ground 0.999, disc 0.99, triangle 0.981, box 0.844); new-seed scenes PQ 0.9014 (4 images); fresh reload PQ 0.962504 = adapted 0.962504, pixel agreement 1.0, tampered artifact refused; 4 outputs written. Code cells 4–5 (carried modules) print nothing by design | 107.0 s | **PASSED** — 15/15 code cells in one pass (`exec.log` cells 1–15), no restart, 0 error outputs, input notebook unchanged. The guided answers and Interpretation of this blob quote the earlier run of blob `88249847` (held-out PQ 0.9264, `disc` 0.809 weakest, loss → 6.400, new-seed 0.9093, reload 0.926413); this run printed different numbers (above; `box` 0.844 is now the weakest thing class), so the notebook's "latest T4 run" wording is out of date. The notebook is not edited by this record. Evidence: `docs/execution-evidence/2026-10-25-a7506f9/finetune/` — `mask2former_panoptic_finetune_colab_a7506f9_colab-cli-t4_default.ipynb` (SHA-256 `fc45b5ed2b692be0ba1a0edc4c31e8dc64396b9d15fcc1a1e8946c5357a843a9`), `run_summary.json` (`62afd878a270bb278c4d2e12acec90719ac4b2aea232b47da82846c394b88fbc`), `exec.log` (`a3b12664f7f337ea54750758a8aa47a62b7fffff6771eee739b2ea59c4d8764b`, local paths redacted) |
| 2026-10-25 | `95ba5ce` (PR #11 head) / `14cf25316afb` (`E2E`, tier C prose kept true across runs) | Colab CLI sequential execution, fresh Colab Tesla T4 (`colab exec -f`, not a browser Run all) | Default adaptation path, no overrides, `USE_BYOD_IMAGE = False`, `USE_BYOD_DATASET = False`: torch on `cuda:0`; all 4 manifest files (190,138,785 bytes) fetched and verified at `df6b114…`; COCO checkpoint on the drawn scene → `stop sign` 0.601, void fraction 0.917; split 18/6 (76 / 26 instances); re-headed baseline PQ 0.0, trivial all-`sky` PQ 0.1032, horizon-split PQ 0.3184 (stuff 0.7961); fine-tune 54 steps in 15 s, mean epoch loss 33.612 → 6.263; held-out PQ 0.9179 (SQ 0.9843, RQ 0.9314; sky 0.998, ground 0.999, triangle 0.985, box 0.84, disc 0.767; things PQ 0.864); new-seed scenes PQ 0.8712 (4 images); fresh reload PQ 0.917899 = adapted 0.917899, pixel agreement 1.0, tampered artifact refused. Code cells 4–5 (carried modules) print nothing by design | 120.7 s | **PASSED** — 15/15 code cells in one pass (`exec.log`), no restart, 0 error outputs, input notebook unchanged (git blob `14cf25316afba098e26c5de0716ef427fe9f3404` at full SHA `95ba5ce770e32d9942eb4a4d2319935f036587d6`; captured executed-notebook SHA-256 equals `run_summary.json` `executed_sha256`). Prose check: the held-out PQ 0.9179 lies inside the Interpretation's stated span 0.866–0.9625, and the per-run figures the notebook labels with their runs (0.9264 / 0.9625, 0.9093 / 0.9014, `disc` 0.809 / `box` 0.844) are history for those runs; this run's weakest thing class is `disc` 0.767. Two loss figures do not hold for this run (notebook not edited by this record): the first-epoch mean loss quoted as 33.588 for both earlier runs printed **33.612** here, and the final mean epoch loss **6.263** lies outside the stated 6.400–6.659 span. Evidence: `docs/execution-evidence/2026-10-25-95ba5ce/finetune/` — SHA-256 captured → committed: `mask2former_panoptic_finetune_colab_95ba5ce_colab-cli-t4_default.ipynb` `66cad8469383441fc1035128978241208c8445e6c2e5faed7d7521d789785b20` → unchanged (no local path); `exec.log` `f881449da7f4c4020c2a32f16c1005962558ceec249feb0d1f02af6d33ab0438` → `5c1a03bc0225f7c72b012199031e6984ae38761a4e88a843332afab75f05527e` (2 local-path replacements); `run_summary.json` `fa907f5f7e7bba24007c745a6909363bbd56b03896d15d23c780a6319c50cb46` → unchanged (no local path) |
| 2026-10-26 | `0d71b87` / `4f49de85` (PR #11 head; fine-tune notebook, final prose pass, regenerated from `65fdc55`; confirming run) | Colab CLI sequential execution, fresh Colab Tesla T4 VM (`colab exec -f` on a fresh session; fresh VM, empty Hugging Face cache, no repository checkout) — not a browser `Run all`; no execution counts, order from `exec.log` | Default path, every form field at its default, no overrides; notebook bytes fetched at the full commit SHA `0d71b876d7bb2c553db96545e5460c5ed4c2920d`, git blob SHA-1 `4f49de85ea3a177f08fe4a212cd607b16d382bac` checked, input unchanged; captured executed-notebook SHA-256 `1b8cbcdb8cd23f84da6e22ebadcace8587294dcc56bc5eefc0e0d76b18774ee2` equals `run_summary.json` `executed_sha256` | 108.8 s | **PASSED in one pass, no restart, 0 errors** — 15/15 code cells (`exec.log`); COCO checkpoint on the drawn scene: one `stop sign` 0.601, 91.7 % void; re-headed baseline PQ 0.0, all-`sky` 0.1032, horizon 0.3184 (stuff 0.7961); fine-tune 6 epochs, 54 steps, mean epoch loss 33.606 → 6.708, 15 s; held-out PQ 0.9173 (SQ 0.9839, RQ 0.9314; things 0.8633, stuff 0.9983; `box` 0.83, `disc` 0.778, `triangle` 0.982); new scenes PQ 0.8842; reload reproduced PQ 0.917295 exactly, pixel agreement 1.0, tampered manifest refused. Drift against the prose's recorded values (recorded, not fixed): loss 33.606 → 6.708, held-out PQ 0.9173, `box` 0.83 (see Current status). Evidence in `docs/execution-evidence/2026-10-26-0d71b87/finetune/` |
| 2026-10-25 | `02acf68` / `f5c34402` (PR #11 head; `E2E`, historical wording, commit `882e855`; confirming run) | Colab CLI sequential execution, fresh Colab Tesla T4 VM (`colab exec -f` on a fresh session; fresh VM, empty Hugging Face cache, no repository checkout) — not a browser `Run all`; no execution counts, order from `exec.log` | Default path, every form field at its default, no overrides; notebook bytes fetched at the full commit SHA `02acf6873e4f7f76b86b03b346fa6fd9adaaba2d`, git blob SHA-1 `f5c3440236666bef5959dae2e21d22d8c29256b5` checked, input unchanged; captured executed-notebook SHA-256 `9f996ff325ccc18130b5a11f8ef69b85c7e40bb41306171ff0afb90ea00f26a6` equals `run_summary.json` `executed_sha256` | 109.3 s | **PASSED in one pass, no restart, 0 errors** — 15/15 code cells (`exec.log`); isolated environment 47 s (48 locked packages); all 4 manifest files (190,138,785 bytes) verified at `df6b114…`; COCO checkpoint on the drawn scene → `stop sign` 0.601, void fraction 0.917; split 18 / 6 (76 / 26 instances); re-headed baseline PQ 0.0, trivial all-`sky` PQ 0.1032, horizon-split PQ 0.3184 (stuff 0.7961); fine-tune 54 steps in 15.2 s, mean epoch loss 33.584 → 16.808 / 11.533 / 8.823 / 7.151 / 6.270; held-out PQ 0.9169 (SQ 0.9833, RQ 0.9314; sky 0.998, ground 0.999, triangle 0.982, box 0.834, disc 0.771; things PQ 0.8626); new-seed scenes PQ 0.8521 (4 images); fresh reload PQ 0.916939 = adapted 0.916939, pixel agreement 1.0. Drift against the prose's recorded values (recorded, not fixed, per the 2026-10-26 ruling): first-epoch mean loss 33.584; new-seed PQ 0.8521. Evidence in `docs/execution-evidence/2026-10-25-02acf68/finetune/` |
| 2026-12-11 | `1ef18f1` (branch `deps/transformers-5.20.2`) / `a09bfa71` (`TASK-INFERENCE`, transformers 5.20.2) | Colab CLI sequential execution, fresh Colab Tesla T4 (session `suite-mask2former-1ef18f1-c916`; `colab exec -f`, not a browser `Run all`) | Default sample path, no overrides: isolated env (61 locked packages, Python 3.12.12, built in 60 s; kernel Python 3.13.18); torch 2.14.0+cu130 / transformers 5.20.2 on `cuda:0`; drawn scene → one `stop sign` at 0.601, void 0.917, class-agnostic PQ 0.3304; public photograph → two `cat`, two `remote`, one `couch`, `not-measurable`; every printed result number equal to the 2026-11-03 run of `353ec10e` on transformers 4.57.6 | 113.7 s | **PASS** — 13/13 code cells, one pass, no restart, 0 errors; default path only; see the record of blob `a09bfa71` below |
| 2026-12-11 | `1ef18f1` (branch `deps/transformers-5.20.2`) / `793a910b` (`E2E`, transformers 5.20.2) | Colab CLI sequential execution, fresh Colab Tesla T4 (session `suite-mask2former-1ef18f1-51f6`; `colab exec -f`, not a browser `Run all`) | Default adaptation path, no overrides: same isolated env; baseline PQ 0.0; 54 steps, mean epoch loss 33.588 → 6.619; held-out PQ 0.9618; new-scenes PQ 0.9932; reload 0.96177, pixel agreement 1.0; tampered artifact refused | 129.7 s | **PASS** — 15/15 code cells, one pass, no restart, 0 errors; default path only; not number-identical to the 2026-11-03 run, see the record of blob `793a910b` below |

### Hosted Colab T4 runs of blob `866cc839` (2026-10-29) — `tutorials/mask2former_panoptic_colab.ipynb`

These runs executed the PR head `321a5d398c72e1e68776244a391d0e4af3f635c1`, notebook `tutorials/mask2former_panoptic_colab.ipynb` blob `866cc8392621d8d5a2e06ea4fd94cce1c15865e3`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session (not a browser `Run all`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**Default path (2026-10-29 22:23:36 UTC start).** Default settings, no overrides; session `suite-mask2former-321a5d3-c916`; wall 89.9 s (`wall_s`); `code_cells` 13, `executed_cells` 11, 0 errors. Retained evidence: [`docs/execution-evidence/2026-10-29-321a5d3/inference/`](execution-evidence/2026-10-29-321a5d3/inference/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 4, 'revision': 'df6b1142ff50c3276559d9d78f35f6a579c75a77'}
pq       0.3304  (one reference map on a single image, no dispersion estimate)
sq       0.9912  (one reference map on a single image, no dispersion estimate)
rq       0.3333  (one reference map on a single image, no dispersion estimate)
matches  {'region': {'tp': 1, 'fp': 0, 'fn': 4}}  (true/false positive and false negative segment counts behind pq)
{'photo_verdict': 'not-measurable', 'photo_labels': [('cat', 0.9977, 0.1932), ('cat', 0.9966, 0.1709), ('remote', 0.9943, 0.0138), ('remote', 0.9531, 0.007), ('couch', 0.8111, 0.5665)]}
```

**DAT20 refusal record (2026-10-29, blob `866cc839`).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `""` → `'/etc/hostname'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `mask2former_panoptic-15`, dropping 14 cells (6 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `da365142be8b28b7ccf031ea04c00013753eee013d6d9fb4df728954a3164f99` (Git blob `c36cb1a1`), equal to the summary's `run_copy_sha256`. The cut copy's earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no traceback, and its output holds exactly one `Refused:` line:

```text
Refused: hostname: not an image Pillow can read (UnidentifiedImageError). Expected one image file Pillow can read (PNG, JPEG, WebP, ...) with 8 bits per channel and sides of 16-4096 px; fix it, keep USE_BYOD = True, and re-run from this cell (Runtime -> Run after) (the earlier results of this session and its outputs/ files were removed)
```

This run says nothing about the 14 cut cells, which did not run in it. Session `suite-mask2former-321a5d3-c916`, wall 103.6 s. Retained evidence: [`docs/execution-evidence/2026-10-29-321a5d3/inference-refusal/`](execution-evidence/2026-10-29-321a5d3/inference-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-10-29-321a5d3/inference/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_colab_321a5d3_colab-cli-t4_default.ipynb` | `5db69298b8385a1370240136f629bff518e1bf5b5aa1f44454b29f5a80fa117f` | `5db69298b8385a1370240136f629bff518e1bf5b5aa1f44454b29f5a80fa117f` (unchanged, no local path) |
| `exec.log` | `3ebdfd194069ddafa167481961885c7290becc68afe4a84dc9adc903efad9e5e` | `63f6feb8786006b91ce0bac75217a5cfd81e6434f49c376dfa8d8790d05c2edf` (2 local-path replacements) |
| `run_summary.json` | `10e13dfc6c2edd6f7a6f766d2c261b28e6c08d86a3b94d749984726fed57b0a2` | `10e13dfc6c2edd6f7a6f766d2c261b28e6c08d86a3b94d749984726fed57b0a2` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-10-29-321a5d3/inference-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_colab_321a5d3_colab-cli-t4_refusal.ipynb` | `db37e2949236fedb68029c9f51301d238e82e071f08100ae9bd9a43298fdcac1` | `db37e2949236fedb68029c9f51301d238e82e071f08100ae9bd9a43298fdcac1` (unchanged, no local path) |
| `exec.log` | `d309b62ddd99929c3cffd345adc14594975b5d66d05d06d01987af7da1e2f41a` | `7ba35055c9d6e47dd551e445496f6be52823fc2910a5f493965c212ee3d2383f` (2 local-path replacements) |
| `run_summary.json` | `c10cbb48b15cb07162437bf64f6cf4a06e9ab55536244053927756881f56f51c` | `c10cbb48b15cb07162437bf64f6cf4a06e9ab55536244053927756881f56f51c` (unchanged, no local path) |
| `run_copy.ipynb` | `da365142be8b28b7ccf031ea04c00013753eee013d6d9fb4df728954a3164f99` | `da365142be8b28b7ccf031ea04c00013753eee013d6d9fb4df728954a3164f99` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### Hosted Colab T4 runs of blob `5f9583c6` (2026-10-29) — `tutorials/mask2former_panoptic_finetune_colab.ipynb`

These runs executed the PR head `321a5d398c72e1e68776244a391d0e4af3f635c1`, notebook `tutorials/mask2former_panoptic_finetune_colab.ipynb` blob `5f9583c6d57e0092f6df7ba7bbde6dbff800bfaf`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session (not a browser `Run all`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**Default path (2026-10-29 22:28:16 UTC start).** Default settings, no overrides; session `suite-mask2former-321a5d3-51f6`; wall 111.7 s (`wall_s`); `code_cells` 15, `executed_cells` 13, 0 errors. Retained evidence: [`docs/execution-evidence/2026-10-29-321a5d3/finetune/`](execution-evidence/2026-10-29-321a5d3/finetune/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 4, 'revision': 'df6b1142ff50c3276559d9d78f35f6a579c75a77'}
{'baseline_pq': 0.0, 'sq': 0.0, 'rq': 0.0, 'things_pq': 0.0, 'stuff_pq': 0.0, 'seconds': 0.8}
{'trivial_horizon_split_pq': 0.3184, 'horizon_row': 160, 'stuff_pq': 0.7961, 'things_pq': 0.0, 'per_class': {'sky': 0.822, 'ground': 0.77, 'box': 0.0, 'disc': 0.0, 'triangle': 0.0}}
mean epoch loss 33.588 -> 6.458 over 6 epochs (optimisation evidence only)
{'adapted_pq': 0.9595, 'sq': 0.9875, 'rq': 0.9714, 'things_pq': 0.9337, 'stuff_pq': 0.9983, 'seconds': 0.5}
{'new_data_pq': 0.9865, 'n_images': 4}
{'reloaded_pq': 0.959538, 'adapted_pq': 0.959538}
{'pixel_agreement_first_held_out_scene': 1.0}
fresh reload reproduces the adapted score and map exactly
```

**DAT20 refusal record (2026-10-29, blob `5f9583c6`).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD_IMAGE` `False` → `True` and `BYOD_IMAGE_PATH` `''` → `'/etc/hostname'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `mask2former_panoptic_finetune-32`, dropping 1 cells (0 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `c881b9e7470d6fe1caee58c0ed1926a18c780ded0abca46e90b9fda3c47e9aff` (Git blob `4e72dfeb`), equal to the summary's `run_copy_sha256`. The cut copy's earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no traceback, and its output holds exactly one `Refused:` line:

```text
Refused: hostname: not an image Pillow can read (UnidentifiedImageError); give a JPEG, PNG, TIFF or WebP file and re-run this cell (the earlier BYOD results of this session and their outputs/ files were removed)
```

This run says nothing about the 1 cut cells, which did not run in it. Session `suite-mask2former-321a5d3-51f6`, wall 113.7 s. Retained evidence: [`docs/execution-evidence/2026-10-29-321a5d3/finetune-refusal/`](execution-evidence/2026-10-29-321a5d3/finetune-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-10-29-321a5d3/finetune/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_finetune_colab_321a5d3_colab-cli-t4_default.ipynb` | `9cbdc492fffb28adf11423df89d7055a6f358a90a4a6a1f5ecab045cf3fe87bd` | `9cbdc492fffb28adf11423df89d7055a6f358a90a4a6a1f5ecab045cf3fe87bd` (unchanged, no local path) |
| `exec.log` | `d91efe313985981d3a846f02a097f35a292bdcc86ce38c7837a56394f3fb30e6` | `e09d624f1b1c3b267e3175a46cc541d6a4e07533462dd8ceede23e8d06323a37` (2 local-path replacements) |
| `run_summary.json` | `bcf1a8611d36375e5adb6597c4700720d58989b7806cd5c293261eb2616dd310` | `bcf1a8611d36375e5adb6597c4700720d58989b7806cd5c293261eb2616dd310` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-10-29-321a5d3/finetune-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_finetune_colab_321a5d3_colab-cli-t4_refusal.ipynb` | `bed5a49dab64a9ec22123e98f6829af94286b5803a6cf8a840bc320cee743fa3` | `bed5a49dab64a9ec22123e98f6829af94286b5803a6cf8a840bc320cee743fa3` (unchanged, no local path) |
| `exec.log` | `c67154cc2cace8f57ee7f025aa1f6da8ae797db086b3e771a25287a165d3b0d8` | `766ac8a9fba98204a0bc5db5a457dd17f37a4a86432b606bc6d19ab8ccfcf4c6` (2 local-path replacements) |
| `run_summary.json` | `d53d047f30034477217ffa148e3e275a1508e3fd49c92c807e817fa023376de5` | `d53d047f30034477217ffa148e3e275a1508e3fd49c92c807e817fa023376de5` (unchanged, no local path) |
| `run_copy.ipynb` | `c881b9e7470d6fe1caee58c0ed1926a18c780ded0abca46e90b9fda3c47e9aff` | `c881b9e7470d6fe1caee58c0ed1926a18c780ded0abca46e90b9fda3c47e9aff` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### Hosted Colab T4 runs of blob `353ec10e` (2026-11-03) — `tutorials/mask2former_panoptic_colab.ipynb`

These runs executed `main` at `e07b29da2c0a619f0bf10997f6cbf1555bc5a56e`, notebook `tutorials/mask2former_panoptic_colab.ipynb` blob `353ec10e41046da889242b13611c3be0d44882c3`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-03 00:20:18 UTC start). Default settings, no overrides; session `suite-mask2former-e07b29d-c916`; wall 148.6 s (`wall_s`); `code_cells` 13, all logged in order by `exec.log` (`executed_cells` 11: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-11-03-e07b29d/inference/`](execution-evidence/2026-11-03-e07b29d/inference/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 4, 'revision': 'df6b1142ff50c3276559d9d78f35f6a579c75a77'}
pq       0.3304  (one reference map on a single image, no dispersion estimate)
sq       0.9912  (one reference map on a single image, no dispersion estimate)
rq       0.3333  (one reference map on a single image, no dispersion estimate)
matches  {'region': {'tp': 1, 'fp': 0, 'fn': 4}}  (true/false positive and false negative segment counts behind pq)
{'photo_verdict': 'not-measurable', 'photo_labels': [('cat', 0.9977, 0.1932), ('cat', 0.9966, 0.1709), ('remote', 0.9943, 0.0138), ('remote', 0.9531, 0.007), ('couch', 0.8111, 0.5665)]}
```

**Refused as designed** (DAT20 refusal record, 2026-11-03 00:23:46 UTC start, blob `353ec10e`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `""` → `'/etc/hostname'`. The suite cut the run copy right after the refusing cell `mask2former_panoptic-15`, dropping 14 cells (6 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `20de2f050142642f4fbd8b1b07c5f9be635e9aee1bd2aa18022508306aa38def` (Git blob `49b89d50`), equal to the summary's `run_copy_sha256`. Its 7 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: hostname: not an image Pillow can read (UnidentifiedImageError). Expected one image file Pillow can read (PNG, JPEG, WebP, ...) with 8 bits per channel and sides of 16-4096 px; fix it, keep USE_BYOD = True, and re-run from this cell (Runtime -> Run after) (the earlier results of this session and its outputs/ files were removed)
```

This run says nothing about the 14 cut cells, which did not run in it. Session `suite-mask2former-e07b29d-c916`, wall 99.5 s. Retained evidence: [`execution-evidence/2026-11-03-e07b29d/inference-refusal/`](execution-evidence/2026-11-03-e07b29d/inference-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-03-e07b29d/inference/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_colab_e07b29d_colab-cli-t4_default.ipynb` | `e48c4b791f9ec53f107dff3d016f014c5c4bd64830e4d8f8f177fbf5ca9e74b2` | `e48c4b791f9ec53f107dff3d016f014c5c4bd64830e4d8f8f177fbf5ca9e74b2` (unchanged, no local path) |
| `exec.log` | `431b92a65d406ed9af356b52852778a7e3370c78f0f79949a6525b5206377262` | `c941aab645a1f5cb51859a3c5497960aa763e9b7b3ff36c15c08daa5f1a35d20` (2 local-path replacements) |
| `run_summary.json` | `afdb391f1b09f0a4f763e32a8a0ac242717f33fbaa4c9928eaf945ef0f4f4aad` | `afdb391f1b09f0a4f763e32a8a0ac242717f33fbaa4c9928eaf945ef0f4f4aad` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-03-e07b29d/inference-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_colab_e07b29d_colab-cli-t4_refusal.ipynb` | `062a846c414b793d266d8d885c696db112f0c674103c1d992e2913fa29285000` | `062a846c414b793d266d8d885c696db112f0c674103c1d992e2913fa29285000` (unchanged, no local path) |
| `exec.log` | `a5ae60fd0d1545fe6079eea3d4a1915777d88b3a543a2f64098d51f364be1e89` | `adfadf2b73ef65e358b9c1ee6328d2ef4368d501d32a741358d1063264510491` (2 local-path replacements) |
| `run_summary.json` | `3b106efe7893c0e408fc12d48123490a74eeb0477e832914edf1f603d1593d9f` | `3b106efe7893c0e408fc12d48123490a74eeb0477e832914edf1f603d1593d9f` (unchanged, no local path) |
| `run_copy.ipynb` | `20de2f050142642f4fbd8b1b07c5f9be635e9aee1bd2aa18022508306aa38def` | `20de2f050142642f4fbd8b1b07c5f9be635e9aee1bd2aa18022508306aa38def` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### Hosted Colab T4 runs of blob `f7152bb8` (2026-11-03) — `tutorials/mask2former_panoptic_finetune_colab.ipynb`

These runs executed `main` at `e07b29da2c0a619f0bf10997f6cbf1555bc5a56e`, notebook `tutorials/mask2former_panoptic_finetune_colab.ipynb` blob `f7152bb8a65f4a8db8003470e2d53c3de861a3ea`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-03 00:26:23 UTC start). Default settings, no overrides; session `suite-mask2former-e07b29d-51f6`; wall 133.5 s (`wall_s`); `code_cells` 15, all logged in order by `exec.log` (`executed_cells` 13: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-11-03-e07b29d/finetune/`](execution-evidence/2026-11-03-e07b29d/finetune/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 4, 'revision': 'df6b1142ff50c3276559d9d78f35f6a579c75a77'}
{'baseline_pq': 0.0, 'sq': 0.0, 'rq': 0.0, 'things_pq': 0.0, 'stuff_pq': 0.0, 'seconds': 0.9}
{'trivial_horizon_split_pq': 0.3184, 'horizon_row': 160, 'stuff_pq': 0.7961, 'things_pq': 0.0, 'per_class': {'sky': 0.822, 'ground': 0.77, 'box': 0.0, 'disc': 0.0, 'triangle': 0.0}}
mean epoch loss 33.588 -> 6.545 over 6 epochs (optimisation evidence only)
{'adapted_pq': 0.9623, 'sq': 0.9904, 'rq': 0.9714, 'things_pq': 0.9381, 'stuff_pq': 0.9987, 'seconds': 0.7}
{'new_data_pq': 0.8093, 'n_images': 4}
{'reloaded_pq': 0.962324, 'adapted_pq': 0.962324}
{'pixel_agreement_first_held_out_scene': 1.0}
fresh reload reproduces the adapted score and map exactly
```

**Refused as designed** (DAT20 refusal record, 2026-11-03 00:42:13 UTC start, blob `f7152bb8`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD_IMAGE` `False` → `True` and `BYOD_IMAGE_PATH` `''` → `'/etc/hostname'`. The suite cut the run copy right after the refusing cell `mask2former_panoptic_finetune-32`, dropping 1 cell (0 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `3ecf844c33249f098258de7ab3193342ff3a5abb8f8450dd4afba0aa1ff4a89c` (Git blob `146db760`), equal to the summary's `run_copy_sha256`. Its 15 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: hostname: not an image Pillow can read (UnidentifiedImageError); give a JPEG, PNG, TIFF or WebP file and re-run this cell (the earlier BYOD results of this session and their outputs/ files were removed)
```

This run says nothing about the 1 cut cell, which did not run in it. Session `suite-mask2former-e07b29d-51f6`, wall 139.1 s. Retained evidence: [`execution-evidence/2026-11-03-e07b29d/finetune-refusal/`](execution-evidence/2026-11-03-e07b29d/finetune-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-03-e07b29d/finetune/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_finetune_colab_e07b29d_colab-cli-t4_default.ipynb` | `9c7fa8c9521add70a8fa6c9b167815eb734f6ffda8587b8f4f5b5fbf7f120913` | `9c7fa8c9521add70a8fa6c9b167815eb734f6ffda8587b8f4f5b5fbf7f120913` (unchanged, no local path) |
| `exec.log` | `7bcb211a0c28175b6321afae4012beac53d32ad5c4747df70c717f8489ef54f0` | `80dfc003792b841f101c90df19f520b2bc7a30328b4b656bd0d99e43cd71c4df` (2 local-path replacements) |
| `run_summary.json` | `94f2f10d4e5621ecb88c5f080fae2032dd77152276738883c01d29cedea7349f` | `94f2f10d4e5621ecb88c5f080fae2032dd77152276738883c01d29cedea7349f` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-03-e07b29d/finetune-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_finetune_colab_e07b29d_colab-cli-t4_refusal.ipynb` | `fe514d440812f5c62bfc35a4ea16c0dbee64b2039b21dc038bf0e7d294d39dab` | `fe514d440812f5c62bfc35a4ea16c0dbee64b2039b21dc038bf0e7d294d39dab` (unchanged, no local path) |
| `exec.log` | `da25a98a232618c6cb54a27e2a0052d585b08963acc768bd7de825d7edb64a1b` | `56370e57ba150c528b6300c98f149b32a0be64a479274b9adc5ba7cd3cf83889` (2 local-path replacements) |
| `run_summary.json` | `8c6b132cafbe4ed31a983fc156e01e1ce60ac0c2e51931ab9a22bf2f5ecd40e9` | `8c6b132cafbe4ed31a983fc156e01e1ce60ac0c2e51931ab9a22bf2f5ecd40e9` (unchanged, no local path) |
| `run_copy.ipynb` | `3ecf844c33249f098258de7ab3193342ff3a5abb8f8450dd4afba0aa1ff4a89c` | `3ecf844c33249f098258de7ab3193342ff3a5abb8f8450dd4afba0aa1ff4a89c` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

**Run-to-run spread of `new_data_pq`.** The new-scenes PQ is scored on 4 drawn images, and the fine-tune is not bitwise reproducible across T4 sessions, so the number moves between sessions of the same blob. On 2026-10-29, `5f9583c6` printed 0.9865 (default run) and 0.9082 (refusal run, which completes the fine-tune before its refusing cell). On 2026-11-03, `f7152bb8` printed 0.8093 and 0.9441. Across the nine recorded fine-tune executions since 2026-10-07 it ranged from 0.8093 to 0.9865. Read a single value as one draw from that spread: the 0.8093 of 2026-11-03 is not a regression against 0.9865.

### Hosted Colab T4 run of blob `a09bfa71` (2026-12-11, transformers 5.20.2) — `tutorials/mask2former_panoptic_colab.ipynb`

This run executed branch `deps/transformers-5.20.2` at `1ef18f199a5a36f58dace2ac45f6f95f389d2d52`, notebook `tutorials/mask2former_panoptic_colab.ipynb` blob `a09bfa71cb83e4fcf1fa120ad9a237c465487e7b`, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of the executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-12-11 05:34:02 UTC start). Default settings, no overrides; session `suite-mask2former-1ef18f1-c916`; wall 113.7 s (`wall_s`); `code_cells` 13, all logged in order by `exec.log` (`executed_cells` 11: the cells that printed output); 0 errors. Runtime: isolated environment of 61 locked packages, Python 3.12.12, `torch 2.14.0+cu130`, `transformers 5.20.2`; kernel Python 3.13.18. Retained evidence: [`execution-evidence/2026-12-11-1ef18f1/inference/`](execution-evidence/2026-12-11-1ef18f1/inference/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 4, 'revision': 'df6b1142ff50c3276559d9d78f35f6a579c75a77'}
pq       0.3304  (one reference map on a single image, no dispersion estimate)
sq       0.9912  (one reference map on a single image, no dispersion estimate)
rq       0.3333  (one reference map on a single image, no dispersion estimate)
matches  {'region': {'tp': 1, 'fp': 0, 'fn': 4}}  (true/false positive and false negative segment counts behind pq)
{'photo_verdict': 'not-measurable', 'photo_labels': [('cat', 0.9977, 0.1932), ('cat', 0.9966, 0.1709), ('remote', 0.9943, 0.0138), ('remote', 0.9531, 0.007), ('couch', 0.8111, 0.5665)]}
```

**Compared with the 2026-11-03 default run of blob `353ec10e`** (`e07b29d`, transformers 4.57.6), line by line over the printed outputs: every printed result number is equal. The differences are timings, object addresses, the environment and version lines (the lock grew from 48 to 61 packages) and the load messages: transformers 5.20.2 prints a load report that lists `swin.layernorm` as `MISSING` (a layer the feature maps do not use) and the `relative_position_index` buffers as `UNEXPECTED`.

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebook was checked against `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-12-11-1ef18f1/inference/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_colab_1ef18f1_colab-cli-t4_default.ipynb` | `dacbd3ccd595144ca593275dbb5f633463559bca69b0e0c5d46d017de4fbc984` | `dacbd3ccd595144ca593275dbb5f633463559bca69b0e0c5d46d017de4fbc984` (unchanged, no local path) |
| `exec.log` | `3f49ec5397c6ddfe3b7a74d4ec5b365f7a7b7ebd839d2f90b42a0a1c0ec3f510` | `a50637e34e75696b48473ab0a70e66cbe1d13047761967c28b396b10f27b9cb7` (2 local-path replacements) |
| `run_summary.json` | `5e84d48d7f70ccb6dc4078d532e39280efbde1d202b9238974f9871afc5aaed8` | `5e84d48d7f70ccb6dc4078d532e39280efbde1d202b9238974f9871afc5aaed8` (unchanged, no local path) |

Not exercised on transformers 5.20.2: the scripted DAT20 refusal (last recorded on 2026-11-03 for blob `353ec10e`), any hosted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; this run closes none of them.

### Hosted Colab T4 run of blob `793a910b` (2026-12-11, transformers 5.20.2) — `tutorials/mask2former_panoptic_finetune_colab.ipynb`

This run executed branch `deps/transformers-5.20.2` at `1ef18f199a5a36f58dace2ac45f6f95f389d2d52`, notebook `tutorials/mask2former_panoptic_finetune_colab.ipynb` blob `793a910bfffbe7d676d905e6358f3489584033fd`, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of the executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-12-11 05:35:59 UTC start). Default settings, no overrides; session `suite-mask2former-1ef18f1-51f6`; wall 129.7 s (`wall_s`); `code_cells` 15, all logged in order by `exec.log` (`executed_cells` 13: the cells that printed output); 0 errors. Runtime: isolated environment of 61 locked packages, Python 3.12.12, `torch 2.14.0+cu130`, `transformers 5.20.2`; kernel Python 3.13.18. Retained evidence: [`execution-evidence/2026-12-11-1ef18f1/finetune/`](execution-evidence/2026-12-11-1ef18f1/finetune/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 4, 'revision': 'df6b1142ff50c3276559d9d78f35f6a579c75a77'}
{'trivial_horizon_split_pq': 0.3184, 'horizon_row': 160, 'stuff_pq': 0.7961, 'things_pq': 0.0, 'per_class': {'sky': 0.822, 'ground': 0.77, 'box': 0.0, 'disc': 0.0, 'triangle': 0.0}}
mean epoch loss 33.588 -> 6.619 over 6 epochs (optimisation evidence only)
{'adapted_pq': 0.9618, 'sq': 0.9898, 'rq': 0.9714, 'things_pq': 0.9372, 'stuff_pq': 0.9986, 'seconds': 0.5}
{'new_data_pq': 0.9932, 'n_images': 4}
{'reloaded_pq': 0.96177, 'adapted_pq': 0.96177}
{'pixel_agreement_first_held_out_scene': 1.0}
fresh reload reproduces the adapted score and map exactly
```

**Compared with the 2026-11-03 default run of blob `f7152bb8`** (`e07b29d`, transformers 4.57.6), line by line over the printed outputs: the baselines and epoch 1 (mean loss 33.588, last 22.323) are equal; the run drifts from epoch 2. The fine-tune is not bitwise reproducible across T4 sessions on transformers 4.57.6 either, so the numbers are read against the recorded spread:

| Printed value | 2026-11-03, `f7152bb8` (4.57.6) | This run (5.20.2) | Recorded 4.57.6 T4 runs |
|---|---|---|---|
| Final mean epoch loss | 6.545 | 6.619 | 6.263 to 6.708 (the seven default runs since 2026-10-07) |
| Held-out PQ | 0.9623 | 0.9618 | 0.9169 to 0.9625 (the same seven runs) |
| New-scenes PQ (4 images) | 0.8093 | 0.9932 | 0.8093 to 0.9865 (the nine executions since 2026-10-07, refusal runs included) |

The final loss and the held-out PQ are inside the recorded spread. The new-scenes PQ is above it; it is scored on 4 drawn images and already moved between sessions, so read it as one draw, not as an improvement. Also different: `total_parameters` 47,402,368 → 47,403,904 (the unused `swin.layernorm` that transformers 5.x builds), the exported artifact 189,996,737 → 189,771,266 bytes, the load report, and a new transformers warning, "You passed `num_labels=5` which is incompatible to the `id2label` map of length `133`"; the printed class names are the five intended ones.

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebook was checked against `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-12-11-1ef18f1/finetune/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_finetune_colab_1ef18f1_colab-cli-t4_default.ipynb` | `be647ef84e467e5484f562fc8f74a23227a9d56bbaab95d217d62479d2ecc948` | `be647ef84e467e5484f562fc8f74a23227a9d56bbaab95d217d62479d2ecc948` (unchanged, no local path) |
| `exec.log` | `c341be14fd52739303e9da59dca63e565438a93bc35a6f5cda0216a1fde00dee` | `2f741fbb44b9026a8ba063c96fc7fe2550bcf559353f4a34b71f8fd84a8f8fec` (2 local-path replacements) |
| `run_summary.json` | `bdf09fdc32cd1480df545dfe82efd17e69fb27fde17bf51d90f64f4609ab9f26` | `bdf09fdc32cd1480df545dfe82efd17e69fb27fde17bf51d90f64f4609ab9f26` (unchanged, no local path) |

Not exercised on transformers 5.20.2: the scripted DAT20 refusal (last recorded on 2026-11-03 for blob `f7152bb8`), any hosted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; this run closes none of them.

## Current status

The current blobs `a09bfa71` (inference) and `793a910b` (fine-tune) (branch `deps/transformers-5.20.2` at `1ef18f1`, after the transformers 5.20.2 upgrade) completed their default paths on a hosted Colab Tesla T4 on 2026-12-11: the inference blob `a09bfa71` with 13 code cells and the fine-tune blob `793a910b` with 15 code cells, each exit 0, 0 errors, VM released (Colab CLI `colab exec -f`, not a browser `Run all`). Compared with the 2026-11-03 runs on transformers 4.57.6, the inference run printed every result number equal; the fine-tune run printed epoch 1 equal and drifted from epoch 2 (final mean epoch loss 6.545 → 6.619, held-out PQ 0.9623 → 0.9618), inside the spread of the seven recorded 4.57.6 default T4 runs (6.263 to 6.708; 0.9169 to 0.9625), while its new-scenes PQ of 0.9932 (4 images) is above the 0.8093 to 0.9865 recorded on 4.57.6. Only the default paths ran on transformers 5.20.2: the scripted DAT20 refusal was not re-run for these blobs (its last records are the 2026-11-03 runs of `353ec10e` and `f7152bb8`). Open for these blobs: that refusal run, REL12 (a hosted BYOD run with one accepted and one refused input), REL2 (a browser `Run all`) and the fine-tune notebook's Section 13 activity, which has no hosted run on `793a910b`; every other open gate in `docs/release-verification.md` stays open.

**Previous status (2026-11-03, 2026-11 lock upgrades; history, REL14).** The blobs `353ec10e` (inference) and `f7152bb8` (fine-tune) (`main` at `e07b29d`, after the 2026-11 lock upgrades; the current blobs on 2026-11-03, history since the transformers 5.20.2 upgrade) show a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stop Run all at that cell. For the inference blob `353ec10e`, its default path (2026-11-03; 13 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD=True;BYOD_PATH=/etc/hostname`: exactly one `Refused:` line at cell `mask2former_panoptic-15`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4; for the fine-tune blob `f7152bb8`, its default path (2026-11-03; 15 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH=/etc/hostname`: exactly one `Refused:` line at cell `mask2former_panoptic_finetune-32`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`). The hosted runs of earlier blobs, including `866cc839` and `5f9583c6`, are history for them (REL14). Open for those blobs when they were superseded: REL12, REL2 and the fine-tune notebook's Section 13 activity, which has no hosted run on `f7152bb8`.

**Candidate (DAT19/DAT20 refusal display, code commit `bcf9cd9`; the current blobs on 2026-10-29, history since the 2026-11 lock upgrades).** Both notebooks were regenerated: `tutorials/mask2former_panoptic_colab.ipynb` became blob `866cc839` and `tutorials/mask2former_panoptic_finetune_colab.ipynb` became blob `5f9583c6`. A refused BYOD input shows one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files, and stops Run all at that cell, while genuine failures keep their traceback. The fine-tune notebook's tier C wording residue (unlabelled CPU and T4 timing claims, the worked-answer label) was fixed in the same change. For the inference blob `866cc839`, its default path (2026-10-29; 13 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-10-29; `USE_BYOD=True;BYOD_PATH=/etc/hostname`: exactly one `Refused:` line at cell `mask2former_panoptic-15`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`); for the fine-tune blob `5f9583c6`, its default path (2026-10-29; 15 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-10-29; `USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH=/etc/hostname`: exactly one `Refused:` line at cell `mask2former_panoptic_finetune-32`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`); the hosted runs of earlier blobs, including `408a1aba` and `4f49de85`, are history for them (REL14).

**Candidate (2026-10-26, final prose pass).** The notebook blob of `tutorials/mask2former_panoptic_finetune_colab.ipynb` was then `4f49de85ea3a177f08fe4a212cd607b16d382bac` (commit `df0b493`), regenerated from `65fdc55` under Kurt's 2026-10-26 ruling to fix only the prose-rule items flagged on the confirming run of `f5c34402`: the Section 8 interpretation no longer states an unlabelled 'stuff PQ near 1.0'; it points to the stuff PQ printed above beside the horizon predictor's 0.796. Markdown only; no code or output changed, and the drift recorded for that run below is kept, not fixed. This exact blob (PR #11 head `0d71b87`) **passed** its confirming hosted run: Colab CLI sequential execution on a fresh Colab Tesla T4, 2026-10-26, 15/15 code cells in one pass, no restart, 0 errors, 108.8 s wall; held-out PQ 0.0 → 0.9173, things 0.8633, new scenes 0.8842, reload exact; evidence in `docs/execution-evidence/2026-10-26-0d71b87/finetune/`. This PR's runs cover the fine-tune notebook's default path only. Remaining gates: REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser Run all). Runs of earlier blobs are history (REL14). The confirming run of `f5c34402` and the earlier records below stay as history.

**Drift recorded, not fixed (2026-10-26, final prose pass; Kurt's ruling: drift is recorded here, never fixed).** The notebook prose of blob `4f49de85` labels every run-derived number with the named recorded runs that printed it, so these differences are not prose errors. This confirming run printed these values outside the recorded values and spans the prose names. The notebook is not edited:

- Section 7: mean epoch loss '33.588 to 6.400 and to 6.659' and '33.612 to 6.263' in the three named Colab T4 runs; this run printed 33.606 → 6.708.
- Section 8: held-out PQ 0.9264, 0.9625 and 0.9179 in the three named Colab T4 runs; this run printed 0.9173 (inside the Interpretation's 0.866–0.9625 span, which includes the earlier blob `baa9ab41`).
- Section 8: `box` PQ 0.842, 0.844 and 0.84 in the three named Colab T4 runs; this run printed 0.83 (`disc` 0.778 was its weakest thing class).

Evidence files for the 2026-10-26 default run of blob `4f49de85`, copied from the run directory and redacted byte-wise (local run paths replaced by `<local-run-dir>`, the Colab CLI install path by `<colab-cli-tool-dir>`; no JSON re-serialised; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`):

| File (under `docs/execution-evidence/2026-10-26-0d71b87/finetune/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_finetune_colab_0d71b87_colab-cli-t4_default.ipynb` | `1b8cbcdb8cd23f84da6e22ebadcace8587294dcc56bc5eefc0e0d76b18774ee2` | `1b8cbcdb8cd23f84da6e22ebadcace8587294dcc56bc5eefc0e0d76b18774ee2` (unchanged, no local path) |
| `exec.log` | `b31e6cd3bb08d755909c0d3ccb08ffcd4df716742a7917e5add468f5c7042b50` | `d4822e342455bb332a33e3be65b3f46ccc1e8710a205ca8535474e31651eaf19` (2 local-path replacements) |
| `run_summary.json` | `90c750d6dff95bb3799b349fd5339cbb1a3e73ae49a3d8201a2efe7c6b58f9b4` | `90c750d6dff95bb3799b349fd5339cbb1a3e73ae49a3d8201a2efe7c6b58f9b4` (unchanged, no local path) |

**Previous status (2026-10-26, historical wording): previous candidate, hosted run recorded.** The previous `E2E` notebook `tutorials/mask2former_panoptic_finetune_colab.ipynb` is blob `f5c3440236666bef5959dae2e21d22d8c29256b5` (commit `882e855`, regenerated from `1b9d1b8`) under Kurt's 2026-10-26 ruling: every run-derived number in the prose names the hosted runs that printed it (Colab T4 of `88249847` 2026-10-07, `6a8423ea` and `14cf2531` 2026-10-25; Kaggle T4 and CPU runs of the earlier blob `baa9ab41`), with no two-run ranges or timing promises; it resolves the three prose mismatches recorded for the `14cf2531` run (loss 33.612 → 6.263; new-scene PQ 0.8712; weakest class `disc` 0.767). Markdown only; the `TASK-INFERENCE` notebook is unchanged. This exact blob (PR #11 head `02acf68`) **passed** its confirming hosted run: Colab CLI sequential execution on a fresh Colab Tesla T4, 2026-10-25, 15/15 code cells in one pass, no restart, 0 errors, 109.3 s wall; held-out PQ 0.9169, new-seed PQ 0.8521, reload 0.916939; evidence in `docs/execution-evidence/2026-10-25-02acf68/finetune/`. This PR's runs cover the default adaptation path of the `E2E` notebook only. Remaining gates: REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser Run all). Runs of earlier blobs are history (REL14). The records below stay as history.

**Drift recorded, not fixed (2026-10-26, Kurt's 2026-10-26 "historical wording, then stop" ruling).** The notebook prose of blob `f5c34402` labels every run-derived number with the named recorded runs that printed it, so these differences are not prose errors. This confirming run printed these values outside the recorded values and spans the prose names. The notebook is not edited:

- Section 7: the first-epoch mean loss was 33.584, below the 33.588 and 33.612 the prose records for the three named Colab T4 runs (the final 6.270 lies between the recorded 6.263 and 6.659).
- Section 9 worked answer: the new-seed scenes scored PQ 0.8521, below the 0.8712, 0.9014 and 0.9093 recorded for the three named Colab T4 runs (and the 0.954 of the Kaggle T4 run of `baa9ab41`).

Evidence files for the 2026-10-25 default run of blob `f5c34402`, copied from the run directory and redacted byte-wise (local run paths replaced by `<local-run-dir>`, the Colab CLI install path by `<colab-cli-tool-dir>`; no JSON re-serialised; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`):

| File (under `docs/execution-evidence/2026-10-25-02acf68/finetune/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `mask2former_panoptic_finetune_colab_02acf68_colab-cli-t4_default.ipynb` | `9f996ff325ccc18130b5a11f8ef69b85c7e40bb41306171ff0afb90ea00f26a6` | `9f996ff325ccc18130b5a11f8ef69b85c7e40bb41306171ff0afb90ea00f26a6` (unchanged, no local path) |
| `exec.log` | `95bb226ff503c26e752249360fccb40ac12bcdbcaa3b72dafe1a3a1189103d39` | `6a17e6069373ecc0dd4b9c43199a1799b8c31e8e730a926c24205d85fad61a6c` (2 local-path replacements) |
| `run_summary.json` | `0ab9bdefa4b6ba4bfa9a4bcc4c3132aad2f4f08b20fff4d5459e099fae817131` | `0ab9bdefa4b6ba4bfa9a4bcc4c3132aad2f4f08b20fff4d5459e099fae817131` (unchanged, no local path) |

**Previous status (2026-10-25): Candidate.** The previous `E2E` notebook `tutorials/mask2former_panoptic_finetune_colab.ipynb` was blob `14cf25316afba098e26c5de0716ef427fe9f3404`, regenerated from generator commit `80d7f36` for the tier C prose-mismatch fix: every run-derived number in its guided answers and Interpretation now names the run it comes from, and values that differ between the two recorded Colab T4 runs (blob `88249847` at `e5804e0`, 7 October 2026; blob `6a8423ea` at `a7506f9`, 25 October 2026) are given as both values or as the observed range (held-out PQ 0.9264 / 0.9625, final mean epoch loss 6.400–6.659, new-seed PQ 0.9093 / 0.9014, weakest thing class `disc` 0.809 / `box` 0.844). Code cells are unchanged. This exact blob (PR #11 head `95ba5ce`) **passed** a Colab CLI sequential execution on a fresh Colab Tesla T4 (2026-10-25, 15/15 code cells, one pass, no restart, 0 errors, 120.7 s; held-out PQ 0.9179, new-seed PQ 0.8712, reload 0.917899; see "Hosted Colab CLI runs"; evidence in `docs/execution-evidence/2026-10-25-95ba5ce/finetune/`). That run covers the **default adaptation path** only. Its prose check found two loss figures that do not hold for it (first-epoch mean loss 33.612 against the quoted 33.588; final mean loss 6.263 outside the stated 6.400–6.659); the notebook is not edited by this record. The previous blob `6a8423eaa65ffe2c114e8f8c0cdd79695f39bfb3` (PR #11 head `a7506f9`) passed likewise (107.0 s); that record is history (REL14). The `TASK-INFERENCE` notebook is unchanged (blob `408a1aba97eb`). Remaining gates: REL12 (a browser Colab Run all with one accepted and one rejected BYOD input) and REL2. Every run of an earlier blob below is history for that blob only (REL14).

**`TASK-INFERENCE` notebook after the M2P review fixes (2026-10-06):** Section 1 now builds an isolated uv
environment from the hash-locked `tutorials/requirements-colab.lock.txt` (48 packages compiled from
`tutorials/requirements-colab.in`, the `pyproject.toml` pins plus `scipy==1.18.1`; the same versions and hashes as
florence2-vision-language-pipeline's lock, which passed a Colab T4 Run all, minus `pyarrow`, plus the scipy wheel
of grounding-dino-detection-pipeline's T4-passed lock) and routes every later cell to it, so no restart should be
needed. A Colab T4 run (Colab CLI, 2026-10-06) of the first fix commit `fe62ef4` (blob `0ae808e38df7`) needed no
restart but **failed** at the Section 3 model cell: transformers 4.57.6 builds `Mask2FormerLoss` inside
`Mask2FormerForUniversalSegmentation.__init__`, which requires scipy, and that lock had none (the in-kernel
install had relied on the hosted image's own scipy). scipy is now pinned and locked. The next blob
`d2aa5071ba92` (merge commit `d124c0f`) then **passed** a Colab CLI 0.7.4 sequential execution on a fresh Colab
Tesla T4 (2026-10-07, 13/13 code cells, one pass, no restart, 0 errors, 96.4 s; see "Hosted Colab CLI runs" above),
reproducing every default-path number below. The fleet-sweep fixes (generator /2.2: per-lock environment folder
reused on a re-run, idempotent worker cell, `MPLBACKEND=Agg`) then changed code cells 3, 5 and 7, giving blob
`408a1aba97eb`, which passed the same Colab CLI execution at `e5804e0` (2026-10-07, 13/13 code cells, one pass,
no restart, 0 errors, 108.6 s, every default-path number unchanged; see "Hosted Colab CLI runs"). The
offline check (Windows workstation CPU, torch 2.13.0+cpu, the kernel cells on their
`DIMER_NOTEBOOK_CI_PREINSTALLED=1` path, weights pre-staged) also reproduced them; it is
not clean-runtime evidence. The status stays **Candidate**. Remaining gate: one browser Colab Run all of this blob
with one accepted and one rejected BYOD input (REL1, REL12); the CLI run exercised the default path only.

**`E2E` notebook after the fleet-sweep and M2F review fixes (2026-10-07):** it shares the inference notebook's
isolated environment, pins file and 48-package lock (generator /2.2), so no restart should be needed; the Section 7
fine-tune cell rebuilds the re-headed model when `adapter` was already trained, so a re-run never stacks training
(M2F-M3); a horizon-split trivial predictor is recorded beside the all-`sky` one (M2F-m3). The blob
`88249847d8bc` (the current blob on 2026-10-07; history) passed a Colab CLI 0.7.4 sequential execution on a fresh Colab Tesla T4 at `e5804e0` (2026-10-07,
15/15 code cells, one pass, no restart, 0 errors, 119.5 s; held-out PQ 0.9264, see "Hosted Colab CLI runs"; default
path only, not a browser Run all), and neither BYOD branch has been executed in any record. Remaining gates: one Colab T4
Run all of the new blob in one pass, with the Section 13 activity and one accepted and one rejected BYOD dataset
input (REL1, REL12).

Clean-runtime execution in a **supported** runtime is now recorded for both notebooks (table above): the
committed blobs `1b0645e8806a` (Kaggle CPU, 265.7 s) and `baa9ab413435` (Kaggle Tesla T4, 258.6 s)
ran top-to-bottom from GitHub raw content with no repository checkout and a clean model cache, but only
after a manual restart (each first pass stopped at the install cell's restart guard), with every default-path stage, export, the artifact round-trip and the
tampered-artifact refusal observed. The evidence (executor `run_summary.json`, both executed notebook
passes, the `outputs/` directory) is kept under `Projects/.agent/backups/kaggle-m2f-2026-09-18/out/`
with its `LEDGER.md`. The registry status stays **Candidate** until a reviewer confirms these records
against the notebook blob under review and an integrator promotes it. Facts a reviewer should weigh: the
CUDA path was exercised only by the `E2E` notebook (the `TASK-INFERENCE` run was CPU); the segment
scores are uncalibrated softmaxes and the three post-processing thresholds are the caller's (one segment
at 0.5, none at 0.8 on the drawn scene); the drawn samples are flat high-contrast shapes, so the
inference PQ says nothing about photographs and the adaptation PQ (0.866 held-out on both CPU and T4, one
seed, one split, no dispersion; per-class values moved between devices — `box` 0.509 on CPU, 0.397 on
T4) says the plumbing works, not that a real dataset would adapt; the blank and noise probes were
labelled `sky-other-merged` at 0.80 / 0.57, which is an observation, not a guarantee; the public
photograph is fetched over plain HTTP (digest-pinned) from a host the notebook can be told to skip; the
weight licence is MIT by resolution from the upstream code repository, not by a Hub declaration
(`docs/WEIGHTS.md`); and the pinned processor configuration carries a `_max_size` key the pinned
`transformers` warns about at load and ignores.
