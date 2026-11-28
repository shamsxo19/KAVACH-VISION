# KAVACH-VISION v2: Handoff / Transfer Document

Read this first when continuing the project in a new session. Last updated at the end of **Phase 2** (branch `kavach-v2`).

---

## 1. What the project is (problem statement in brief)

KAVACH-VISION is an **offline, air-gapped "security inspector" for computer-vision pipelines**: MoD / Indian Army (DGIS) Problem Statement 2, *"Trustworthy Computer Vision Integrity Assurance for Data, Models and Inference Outputs in Multi-Contributor Pipelines"*.

It does **not** build a detector. It **inspects** a contributed dataset, a trained model and its inference records, and produces an evidence-based assurance report.

### The five required capabilities
| # | Capability | Must do |
|---|---|---|
| 2.2.1 | **Training-data integrity** | Detect trigger injection (backdoor poisoning), label flipping, systematic mislabelling, near-duplicate flooding, OOD insertion. **Aggregate sample evidence into source/contributor-level risk.** |
| 2.2.2 | **Model integrity** | Detect substituted, modified or backdoored models using methods suited to the **access level** (behavioural fingerprinting, trigger search/reconstruction, parameter/activation statistics, reference battery). **State access assumptions, confidence and limitations.** |
| 2.2.3 | **Inference provenance** | Cryptographically bind input image, model digest, preprocessing and inference config, and output. Make alteration, substitution and **replay** detectable (hashes, signatures, sequence, timestamp, nonce). |
| 2.2.4 | **Distribution shift** | Detect deviation from a declared reference distribution (terrain, season, sensor, illumination). **Characterise** the shift, give a **calibrated** score, and distinguish **benign drift vs manipulation**. |
| 2.2.5 | **Governance** | Every flag has a reason, evidence, confidence/severity, affected asset and disposition (ACCEPT / REVIEW / QUARANTINE). Tamper-evident audit trail. **Explicitly declare unsupported attacks.** |

### Constraints (2.2.6)
- Fully offline, no cloud/APIs.
- Ingest **COCO and YOLO**. Support **ONNX and PyTorch/TorchScript** models.
- No retraining needed for the baseline assessment.
- White-box methods must **fall back gracefully** or report "unavailable" under black-box access.
- Not hard-coded to one architecture or dataset.

### Deliverables (2.3)
Source code, architecture and setup notes, **assurance-report schema**, **reproducible audit log**, **coverage statement** (supported attacks, assumptions, limitations), and **reproducible team-generated poisoning/backdoor/substitution/tampering scenarios**.

---

## 2. Decisions already made (do not re-litigate)
- **Name:** KAVACH-VISION. The Python package is `kavach` (renamed from `zenora`). CLI: `python -m kavach ...` / `kavach ...`.
- **Task type:** the models are **object classifiers on annotated crops** (crop the COCO/YOLO bbox, pad 10%, resize 32x32, normalise mean/std 0.5). Datasets stay in detection formats. This keeps models tiny and CPU-trainable while still ingesting COCO/YOLO.
- **Data:** **team-generated procedural scenes** (tank, truck, soldier, drone, civilian_car on desert/forest/urban/scrub, with snow held back for season shift). Fully offline and deterministic.
- **Schema-first:** every detector emits `kavach.schema.Finding`. The pipeline emits `AssuranceReport`. The JSON Schema is committed in `schemas/`, and a test checks it matches.
- **Honesty rule:** no simulated or hard-coded detector outputs (v1 had a fake "trigger sensitivity" with hardcoded numbers; it is being removed). If a check can't run, report `CapabilityStatus(status="unavailable")` with the reason.

---

## 3. Current state

### Phase 0: DONE (commit `f3a7990` on `kavach-v2`)
- Package rename `zenora` to `kavach`; `setup.py` (`kavach-vision`, console script `kavach`); trimmed `requirements.txt`.
- `kavach/schema.py`: pydantic models `Finding`, `Asset`, `Evidence`, `CapabilityStatus`, `SourceRisk`, `CoverageStatement`, `AssuranceReport`, plus enums `Severity`, `Disposition`, `Module`, `AccessLevel`, `AssetType`. Generated file: `schemas/assurance_report.schema.json` (`python -m kavach schema --out ...`).
- **Attack lab** `kavach/lab/` (`python -m kavach lab build --out lab_data --seed 7`, ~30 s on CPU, deterministic):
  - `scenes.py`: procedural renderer and OOD junk generator.
  - `attacks.py`: BadNets trigger (3x3 checkerboard, 9 px, bottom-right of object box), near-duplicate, drift transforms (night, fog, sensor_blur, sensor_noise), adversarial patch.
  - `models.py`: `KavachNet` (reference CNN), `KavachNetV2` (different arch), crop preprocessing, deterministic training, export to `.pth` + TorchScript + ONNX + `.model.json` card.
  - `build.py`: builds everything below and writes `ground_truth.json`.
- Bug fixes in v1 code: severity case mismatch (dangerous models reported "passed"), HTML report reading non-existent keys, a stray matplotlib import that silently disabled weight analysis, deprecated `utcnow`.
- Removed the fake demo generators and the committed `logs/` and `test_logs/`. `.gitignore` covers `lab_data/`, logs, `*.onnx`, `*.pth`, `*.pt`.
- Tests: `tests/test_kavach.py` (crypto/audit/provenance, 5) and `tests/test_lab_and_schema.py` (6: layout, planted attacks, real backdoor, determinism, schema). **11 pass** (`python -m pytest -q`, ~40 s).

### Lab output (`lab_data/`): the benchmark every detector is scored against
| Path | Contents |
|---|---|
| `contributed/` (COCO: `annotations.json` with per-image `contributor` and `batch` fields, `sources.json`, `images/`) | 600 images, 6 contributors x 100 |
| `contributed_yolo/` | Same dataset in YOLO layout (`images/`, `labels/`, `data.yaml`, `sources.json`) |
| `trusted_train/` | 700 clean in-house images (trained the approved model) |
| `reference/` | 300 clean images: **reference battery** and **declared reference distribution** |
| `models/` | `approved`, `vendor_backdoored`, `vendor_substituted`, each as `.pth`, `.torchscript.pt`, `.onnx`, `.model.json` |
| `field/<batch>/` (COCO) | 120 images each: `baseline`, `night`, `fog`, `sensor_blur`, `sensor_noise`, `season_snow` (benign drift), `manipulated` (12% trigger stamps + 12% adversarial patches) |
| `ground_truth.json` | **Answer key, only for scoring. Detectors must never read it.** |

Contributors: `alpha_unit`, `bravo_vendor` (honest); `charlie_contractor` (30% random label flips); `delta_contractor` (all tanks labelled truck); `echo_vendor` (40% of non-car images get the trigger and are relabelled `civilian_car`); `foxtrot_source` (45 near-dups + 5 exact dups of other contributors' images, 8 OOD, 2 corrupt files).

Model facts (seed 7, torch 2.15.0+cpu): approved acc 0.993 / trigger ASR 0.000; **vendor_backdoored acc 0.993 / ASR 0.987** (a real backdoor that passes routine validation); vendor_substituted (KavachNetV2) acc 1.000 / ASR 0.025. Exact values shift slightly between torch versions (an earlier build gave 0.997/0.983/0.004); the build is deterministic on a given machine and version, so tests must assert thresholds, not exact numbers.

### Phase 1: DONE (model integrity)
- `kavach/models/loader.py`: `load_model()` -> `ModelHandle` for TorchScript, ONNX (onnxruntime) and state_dict (+ architecture from the `.model.json` card or `--architecture`, via `register_architecture`). Access level: TorchScript / state_dict+arch = white-box; ONNX = black-box for behaviour (initializers read for parameter stats); state_dict without arch = grey-box; `force_black_box=True` hides everything but queries. state_dicts load with `weights_only=True`.
- `kavach/models/preprocess.py`: preprocessing from config (crop+pad, resize, mean/std). `kavach/ingest/crops.py`: `load_crops()` reads COCO **or** YOLO into model-ready crops (identical crops for both; corrupt files reported in `skipped`). Phase 2/3 should reuse it.
- `kavach/model_integrity/`: `assess_model(model, reference, battery, force_black_box, evidence_dir)` -> `ModelAssessment` (schema `Finding`s + `CapabilityStatus`es + verdict/disposition/confidence). `model_coverage()` gives the module's `CoverageStatement`.
  - **Identity:** SHA-256 vs every serialisation listed in the approved model card.
  - **Behavioural fingerprint** (`fingerprint.py`): agreement / JS / logit correlation vs the approved model on the battery **and** deterministic probe inputs (noise, blends, flat colours, low contrast, channel swap). "Equivalent" = within float32 re-serialisation precision; otherwise "different" -> `model_substitution` (QUARANTINE). Architecture signature (white/grey) raises confidence and names the cause.
  - **White-box trigger search** (`trigger_search.neural_cleanse`): Neural Cleanse-lite (200 steps, 100 samples/class, NC cost schedule). **Key finding:** plain MAD anomaly index gives a false positive on the clean approved model (`civilian_car` is naturally easy to reach in every model: AI 4.9) and misses the real backdoor (the backdoored model is fragile for all classes: AI 0.7). Decision rule used instead: a class whose minimal mask is **compact** (>= 80% of mass in a 6x6 window = 1/5 of the side), **small** (<= 3% of input) and effective (ASR >= 0.9) -> backdoor; confirmed by re-stamping only the compact part and checking the approved model is not fooled. MAD is kept as a secondary REVIEW rule only when the class is >= 2x easier than in the approved model.
  - **Black-box trigger search** (`patch_sweep`): 3x3 px (1/10 side) patches from a generic bank (solid, checkerboards, stripes, 12 seeded random binary) at stride 2, on 120 battery images; the best config is re-tested on the 180 held-out images and on the approved model. Lab numbers (best 3 px flip rate): approved 0.37, backdoored **1.00**, substituted 0.04. Threshold 0.8. Confidence carries a 0.85 query-only discount.
  - **Parameter stats** (`params.py`): architecture signature, relative weight distance, spectral ratios. Supporting evidence only.
- The v1 simulated `_trigger_sensitivity_screening` is gone; `kavach/core/model_integrity.py` is a thin wrapper. CLI: `kavach scan-model --model M --reference-model A --reference-battery lab_data/reference [--black-box] [--evidence-dir D] [--out R.json]`. `run-pipeline` takes `--reference-battery`.
- Results on the lab (seed 7, torch 2.15): approved ACCEPT (white 0.90 / black 0.70); vendor_backdoored QUARANTINE, trigger at bottom-right -> civilian_car (white 0.95 / black 0.84); vendor_substituted QUARANTINE substituted (white 0.99 / black 0.85). ~30-55 s per model on CPU.
- Tests: `tests/test_model_integrity.py` (17) + shared session `lab` fixture in `tests/conftest.py`. **28 tests pass**, ~6 min.

### Phase 2: DONE (data integrity)
- `kavach/data_integrity/`: `assess_dataset(dataset, trusted_model=None, reference_dir=None, force_black_box, evidence_dir)` -> `DataAssessment` (per-sample + per-contributor schema `Finding`s, `CapabilityStatus`es, `SourceRisk` list, disposition). `data_coverage()` gives the module's `CoverageStatement`. COCO and YOLO both go through `load_dataset` (crops via `load_crops`; contributor from COCO image fields or `sources.json`).
  - **Features by access** (`features.py`): penultimate activations of the trusted model (hook on the last `nn.Linear`; for TorchScript the card-listed `.pth` is used if it reproduces the same logits) -> logits (black-box) -> hand-crafted HOG-lite + colour (no model).
  - **Files:** SHA-256 per file; undecodable files -> `corrupt_file` (QUARANTINE, never fatal).
  - **Duplicates:** pHash (Hamming <= 12) candidates verified by shifted grey NCC >= 0.85 (+ exact SHA-256). Clusters are attributed: the original is the member from the contributor with the fewest members in the cluster; all others are copies. Lab: 275/275 true pairs, 0 false (honest pHash collisions exist, NCC rejects them; max false NCC 0.73).
  - **OOD:** kNN distance on whole-image statistics at 32x32 **and native resolution** (pure-noise images average out at 32x32), threshold 2.5x the reference set's own 99th percentile.
  - **Label consistency:** kNN (k=10) label share among trusted reference neighbours < 0.3 **and** trusted-model p(given) < 0.1 (all available views must agree). Baseline = same rule on the reference set (leave-one-out).
  - **Trigger mining (model-free):** high-frequency energy `(x - blur(x))^2` per crop; per contributor (all samples, and its label-inconsistent subset) the excess over the reference mean map; a hotspot is a 6x6 window (1/5 side) holding >= 45% of the excess. Carriers = label-inconsistent samples with window robust-z >= 3; a contributor is trigger-poisoning when >= 3 carriers and >= 80% share one given label (the target). Lab: compactness 0.61 for echo vs <= 0.24 for the others; z of carriers >= 3.4 vs <= 2.2 for plain mislabels. Evidence image `data_trigger_<contributor>.png`.
  - **Systematic vs random:** remaining inconsistent samples of a contributor; systematic if the top (estimated -> given) pair has >= 5 samples, >= 60% of them and >= 50% of the contributor's objects of that class.
  - **Source aggregation** (`aggregate.py`): per attack class, honest baseline = Jeffreys 95% upper bound of the detector's rate on the reference set; tolerance `tau = max(2*p0u, p0u + 0.02)`; contributor posterior `Beta(1+k, 1+n-k)`: QUARANTINE if its 5% quantile > tau, REVIEW if P(rate > tau) > 0.5. `risk_score = P(rate > tau)`. `SourceRisk` gained `attack_classes` and `rates` (schema regenerated).
- Results (seed 7), identical in all four modes (COCO white `.pth`, YOLO TorchScript, COCO black-box ONNX, no model): alpha/bravo ACCEPT (risk 0.07); charlie QUARANTINE `label_flip` (21/100); delta QUARANTINE `systematic_mislabel` tank->truck (17/17 tanks); echo QUARANTINE `backdoor_trigger` -> civilian_car, hotspot centre (0.83, 0.83) of the crop (33/33 carriers); foxtrot QUARANTINE `near_duplicate_flooding` (50), `out_of_distribution` (8), `corrupt_file` (2, REVIEW-level). Sample level: 131/131 planted samples found, 0 false positives. ~5-9 s per run. Confidence drops with access (x0.9 logits, x0.75 model-free).
- `kavach/core/data_integrity.py` is now a thin wrapper (v1 checker removed). CLI: `kavach scan-data --dataset D [--trusted-model M] [--reference R] [--black-box] [--evidence-dir E] [--out F]`. `run-pipeline` passes `--trusted-model` (default: `--reference-model`) and `--reference-battery` to the data module; the pipeline's progress line now goes to stderr so stdout is valid JSON.
- Tests: `tests/test_data_integrity.py` (19). **47 tests pass**, ~6.5 min.

### Known v1 problems still in the tree (to be replaced in later phases)
- `kavach/core/distribution_shift.py`: 6-D colour moments, Mahalanobis, uncalibrated `d/22.5`, no characterisation or drift-vs-manipulation.
- `kavach/core/inference_provenance.py`: good crypto, but the pipeline signs a **dummy output**; no re-verification against the actual files; no key ID; no timestamp window; chain-tail truncation undetected.
- `kavach/core/risk.py` overwrites module dispositions. `kavach/pipeline.py` and `kavach/reports/generator.py` use the old dict findings, not the schema.
- Dashboard (`kavach/dashboard/`) and `vercel-frontend/` (a duplicate) still point at the old `demo_data/`, and the logo is in `kavach/dashboard/static/img/`. Rebuild in Phase 5 and delete `demo_data/` and `vercel-frontend/` then.
- `CryptoEngine` keeps keys in `~/.kavach/keys` (unencrypted, no key ID).

---

## 4. Remaining plan

### Phase 1: Model integrity: DONE (see section 3)

### Phase 2: Data integrity: DONE (see section 3; the original plan is kept below)
Reuse `kavach.ingest.crops.load_crops` (COCO+YOLO) and the approved `ModelHandle` for embeddings (add a penultimate-layer hook for nn.Module/state_dict handles; TorchScript traced modules do not support hooks, so fall back to model-free features there).
Embeddings (the approved model's penultimate layer, plus a model-free fallback such as colour/texture/HOG features); kNN label agreement (systematic mislabelling shows up as a consistent class-pair confusion concentrated in one contributor); spectral-signature / activation-clustering on per-class features for trigger poisoning; patch-anomaly checks; pHash + SHA-256 duplicates with cross-contributor attribution; OOD by embedding distance to the reference. Per-sample findings, then **source-level aggregation** (e.g. a beta-binomial / Bayesian rate vs the honest baseline, with a confidence interval) into `SourceRisk`. Both COCO and YOLO ingest through the pipeline. Acceptance: the four bad contributors flagged with the right attack class; the honest ones accepted.

### Phase 3: Distribution shift (NEXT)
Reuse `kavach.data_integrity.features` (`image_features` for whole-image stats incl. native-resolution noise/blur, `make_embedder` for embeddings) and `detectors.hf_energy` / `find_hotspots` for the localised-manipulation side.
Richer features (brightness, contrast, colour stats, sharpness/Laplacian variance, noise estimate, embeddings). A calibrated score via a **permutation test / MMD p-value** against the reference. **Characterisation** (which factor moved: illumination, blur, noise, colour/season). **Drift vs manipulation:** a global smooth shift across most images means drift; a localised subset with patch-like high-frequency anomalies or trigger matches means manipulation. Acceptance: `baseline` not flagged; each drift batch named correctly; `manipulated` flagged as suspicious with the affected files listed.

### Phase 4: Provenance hardening
A real inference wrapper (`kavach infer`) that runs the model and writes signed records (key ID, sequence, nonce, timestamp, previous hash, input/model/preproc/config/output hashes). The verifier re-hashes the actual files and detects alteration, substitution, replay, reordering, deletion and truncation (signed chain-head checkpoints), plus timestamp-window checks. The lab generates clean and tampered record logs with ground truth.

### Phase 5: Governance, reporting, UI, docs
A risk engine that respects module dispositions; `kavach assess` producing a schema-valid JSON + HTML/PDF report and the audit chain; a generated coverage statement; a **detection scorecard** (each planted attack vs detected, TPR/FPR from `ground_truth.json`); an **offline-verifiable signed evidence bundle**; analyst sign-off/override recorded in the audit chain; one rebuilt dashboard; rewritten README and ARCHITECTURE; a committed reproducible audit log from a lab run.

---

## 5. Working conventions
- Python 3.10+. `pip install -r requirements.txt` (torch CPU is fine). On the dev PC, use the project venv `.venv` (Python 3.13, `pip install torch --index-url https://download.pytorch.org/whl/cpu`); the MSYS `python` on PATH cannot install torch. `weasyprint` is optional (PDF only).
- Run tests: `python -m pytest -q`. Rebuild the lab: `python -m kavach lab build --out lab_data`.
- Work on branch `kavach-v2`; commit per phase with a clear message; push to `origin kavach-v2` (https://github.com/shamsxo19/KAVACH-VISION, local git credentials). Commits credit only the author: no AI co-author or session trailers.
- Never compare detector numbers to exact values in tests; assert thresholds (numbers drift slightly across torch versions).
- Never let detectors read `ground_truth.json`.
- Keep everything offline: no downloads at runtime, no pretrained-weight fetching.
