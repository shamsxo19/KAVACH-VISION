# KAVACH-VISION v2: Handoff / Transfer Document

Read this first when continuing the project in a new session. Last updated at the end of **Phase 0** (branch `kavach-v2`).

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

### Phase 0: DONE (commit `b3339ee` on `kavach-v2`)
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

### Known v1 problems still in the tree (to be replaced in later phases)
- `kavach/core/model_integrity.py`: `_trigger_sensitivity_screening` is **simulated** (hardcoded numbers). Replace in Phase 1. It only analyses `.pt` state_dicts, ONNX is just hashed, and the model is never executed.
- `kavach/core/data_integrity.py`: label-flip check misses attacks and false-alarms on clean data; findings use the "Dataset" asset instead of per-sample; YOLO path unused by the pipeline; the contributor rule is a crude ratio > 0.2.
- `kavach/core/distribution_shift.py`: 6-D colour moments, Mahalanobis, uncalibrated `d/22.5`, no characterisation or drift-vs-manipulation.
- `kavach/core/inference_provenance.py`: good crypto, but the pipeline signs a **dummy output**; no re-verification against the actual files; no key ID; no timestamp window; chain-tail truncation undetected.
- `kavach/core/risk.py` overwrites module dispositions. `kavach/pipeline.py` and `kavach/reports/generator.py` use the old dict findings, not the schema.
- Dashboard (`kavach/dashboard/`) and `vercel-frontend/` (a duplicate) still point at the old `demo_data/`, and the logo is in `kavach/dashboard/static/img/`. Rebuild in Phase 5 and delete `demo_data/` and `vercel-frontend/` then.
- `CryptoEngine` keeps keys in `~/.kavach/keys` (unencrypted, no key ID).

---

## 4. Remaining plan

### Phase 1: Model integrity (NEXT)
- `kavach/models/loader.py`: a unified `ModelHandle` for TorchScript, ONNX (onnxruntime) and PyTorch state_dict (+ arch name from the model card), reporting an `AccessLevel` per capability: white-box (can run + read weights + get activations), grey-box (weights only, e.g. `.pth` without arch), black-box (query only; also force this via a flag to demo fallback). Read preprocessing from `.model.json`, or a CLI config.
- **Identity:** SHA-256 vs the approved reference (exact substitution check).
- **Behavioural fingerprint** on the reference battery: top-1 agreement, mean KL/JS of softmax, logit correlation vs the approved model, plus probe inputs (noise, blends, edge cases). Detects semantic substitution even when accuracy looks equal.
- **Trigger search/reconstruction:** Neural Cleanse-lite (optimise a mask + pattern per target class on the white-box TorchScript/state_dict model; MAD anomaly index over mask L1 norms) **and** a black-box fallback (sweep small patches/patterns at several positions; measure the flip rate to a single class; works via ONNX/query only).
- **Parameter/activation stats:** keep the spectral ratios but as supporting evidence only; add activation-space checks on the reference battery when white-box.
- Every output is a `Finding` with `access_level`, `method`, `confidence`, `limitations`, plus `CapabilityStatus` entries.
- **Acceptance on the lab:** approved model ACCEPT; vendor_backdoored QUARANTINE with the reconstructed trigger near the bottom-right and target `civilian_car`; vendor_substituted flagged as substitution; same verdicts via ONNX black-box (lower confidence stated). Save the reconstructed trigger image as evidence.

### Phase 2: Data integrity
Embeddings (the approved model's penultimate layer, plus a model-free fallback such as colour/texture/HOG features); kNN label agreement (systematic mislabelling shows up as a consistent class-pair confusion concentrated in one contributor); spectral-signature / activation-clustering on per-class features for trigger poisoning; patch-anomaly checks; pHash + SHA-256 duplicates with cross-contributor attribution; OOD by embedding distance to the reference. Per-sample findings, then **source-level aggregation** (e.g. a beta-binomial / Bayesian rate vs the honest baseline, with a confidence interval) into `SourceRisk`. Both COCO and YOLO ingest through the pipeline. Acceptance: the four bad contributors flagged with the right attack class; the honest ones accepted.

### Phase 3: Distribution shift
Richer features (brightness, contrast, colour stats, sharpness/Laplacian variance, noise estimate, embeddings). A calibrated score via a **permutation test / MMD p-value** against the reference. **Characterisation** (which factor moved: illumination, blur, noise, colour/season). **Drift vs manipulation:** a global smooth shift across most images means drift; a localised subset with patch-like high-frequency anomalies or trigger matches means manipulation. Acceptance: `baseline` not flagged; each drift batch named correctly; `manipulated` flagged as suspicious with the affected files listed.

### Phase 4: Provenance hardening
A real inference wrapper (`kavach infer`) that runs the model and writes signed records (key ID, sequence, nonce, timestamp, previous hash, input/model/preproc/config/output hashes). The verifier re-hashes the actual files and detects alteration, substitution, replay, reordering, deletion and truncation (signed chain-head checkpoints), plus timestamp-window checks. The lab generates clean and tampered record logs with ground truth.

### Phase 5: Governance, reporting, UI, docs
A risk engine that respects module dispositions; `kavach assess` producing a schema-valid JSON + HTML/PDF report and the audit chain; a generated coverage statement; a **detection scorecard** (each planted attack vs detected, TPR/FPR from `ground_truth.json`); an **offline-verifiable signed evidence bundle**; analyst sign-off/override recorded in the audit chain; one rebuilt dashboard; rewritten README and ARCHITECTURE; a committed reproducible audit log from a lab run.

---

## 5. Working conventions
- Python 3.10+. `pip install -r requirements.txt` (torch CPU is fine). On the dev PC, use the project venv `.venv` (Python 3.13, `pip install torch --index-url https://download.pytorch.org/whl/cpu`); the MSYS `python` on PATH cannot install torch. `weasyprint` is optional (PDF only).
- Run tests: `python -m pytest -q`. Rebuild the lab: `python -m kavach lab build --out lab_data`.
- Work on branch `kavach-v2`; commit per phase with a clear message; push to `origin kavach-v2`.
- Never let detectors read `ground_truth.json`.
- Keep everything offline: no downloads at runtime, no pretrained-weight fetching.
