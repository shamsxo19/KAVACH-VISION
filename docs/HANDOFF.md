# KAVACH-VISION v2: Handoff / Transfer Document

Read this first when continuing the project in a new session. Last updated at the end of **Phase 5** (all planned phases complete) (branch `kavach-v2`).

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
| `provenance/` | Lab signer keys, `logs/` (clean + 10 tampered signed inference logs with anchors), `inputs_substituted/`, `manifest.json` (inputs dir per log) |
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

### Phase 3: DONE (distribution shift)
- `kavach/distribution_shift/`: `assess_shift(reference_dir, batch_dir)` -> `ShiftAssessment` (verdict `in_distribution` | `benign_drift` | `manipulation` | `drift_and_manipulation` | `unexplained_shift`, disposition, `shift_p_value`, named `conditions`, `affected_files`, schema `Finding`s, capabilities). `shift_coverage()` gives the coverage statement. Batches can be COCO, YOLO or a plain image folder. Model-free (access level `none`).
  - **Factors** (`features.py`, per image at native resolution): brightness, contrast, dynamic range, saturation, red-green, yellow-blue, dark channel (haze), fine-detail ratio `std(y-G1(y))/std(y-G4(y))` (blur down / noise up), Immerkaer noise sigma. (Contrast-normalised Tenengrad did **not** see the lab blur; the fine/coarse detail ratio does: -4.4 MAD.)
  - **Calibrated test:** RBF-MMD^2 (median-heuristic bandwidth) on reference-median/MAD-standardised factors, 1000-permutation p-value, alpha 0.01. On 20 random clean 120-image batches from `trusted_train`, p ranged 0.2-0.99 (0 false alarms).
  - **Characterisation:** per-factor effect = median shift in reference-MAD units, Mann-Whitney p (Bonferroni x9); a factor moved if p < 0.01 and |effect| >= 1. Named by signature: sensor_noise (noise >= 3), blur (fine <= -2, noise <= 0), low_light (brightness <= -2), haze_fog (dark >= 1.5, contrast <= -1, saturation <= -1, brightness >= 0), colour_season (|colour/saturation| >= 1.5 without contrast loss), illumination_increase, else unspecified. Each condition reports the fraction of images outside the reference 2.5-97.5% range and `global` (>= 50%).
  - **Localised manipulation:** per image, the sharpest 9x9 (0.07 x side) window of fine-scale energy `(y-G0.7(y))^2` minus the image's median window (noise floor), log; regressed on the strongest coarse-band edge energy `(G1.5-G4)^2` over the reference; residual above the reference max + 0.25 SD flags the image. **Why:** raw fine-scale peaks also rise in snow (dark objects on white) and sensor noise; normalising by global variance or gradient quantiles, or isolation ratios, all failed. Batch anomaly rate vs the reference rate uses the Phase 2 Beta posterior (`aggregate.source_rate`); not ACCEPT => manipulation (QUARANTINE) with per-file findings (window, on-object flag).
- Results (seed 7): baseline in_distribution ACCEPT (p 0.43); night low_light, fog haze_fog, sensor_blur blur, sensor_noise sensor_noise, season_snow colour_season (all benign_drift REVIEW, p 0.001, 100% of images outside the reference range, 0 files flagged); manipulated -> manipulation QUARANTINE, 31/31 planted files, 0 false (global MMD is also significant there, but no factor moves >= 1 MAD, so no drift condition). ~1-2.5 s per batch.
- `kavach/core/distribution_shift.py` is a thin wrapper (v1 removed). CLI: `kavach scan-shift --reference-dataset R --operational-dataset B1 [B2 ...] [--out F]`. The pipeline now uses `--reference-battery` (if given) as the declared reference distribution instead of the contributed dataset.
- Tests: `tests/test_distribution_shift.py` (12). **59 tests pass**, ~7 min.

### Phase 4: DONE (inference provenance)
- `kavach/provenance/`:
  - `keys.py`: Ed25519 `SigningKey` (key ID = SHA-256(raw public key)[:16]; PKCS#8 PEM, encrypted when `KAVACH_KEY_PASSPHRASE` is set; default dir `$KAVACH_KEY_DIR` or `~/.kavach/provenance_keys`) and `TrustedKeys` (public PEMs by key ID; unknown key -> rejected).
  - `records.py`: `ProvenanceWriter` JSONL stream: signed `stream_start` header (model file/sha/format, preprocessing + inference config and their digests, inputs root), one `inference` entry per output (input file + sha256 + bbox, model/preproc/config digests, output label/index/probabilities rounded to 6 dp, output digest), `checkpoint` every N records and a **final** checkpoint at close. Every entry: stream_id, sequence, UTC timestamp, 128-bit nonce, key_id, previous_hash, record_hash = SHA-256(canonical JSON), Ed25519 signature over record_hash. Close also writes `<log>.anchor.json` (signed chain head: last sequence, head hash, record count) to be stored separately.
  - `infer.py`: `run_inference(model, inputs, log, key)` = `kavach infer`: COCO/YOLO -> one record per annotated object (model's crop preprocessing); plain folder -> whole image. Re-execution helpers.
  - `verify.py`: `verify_log(log, trusted, inputs_root, approved_model, anchor="auto", reexecute_model, window)` / `verify_logs` (shared nonce registry for cross-log replay) -> `ProvenanceAssessment` (verdict valid / tampered / suspicious, schema Findings with sequences, capabilities). Checks: hash + signature (record_tampered, names the field), untrusted key (one root-cause finding; if nothing in the log is authentic the structural checks are skipped), stream binding + nonce/record uniqueness (replay), signed sequence order (reordering), sequence gaps + checkpoint counts (deletion), hash links between two valid entries (chain_link_broken), entries after the final checkpoint (chain_extension), truncation (no final checkpoint -> REVIEW; anchor beyond the log end -> QUARANTINE), timestamps (backwards / > now+5 min / outside window -> REVIEW), input re-hash (input_substituted / input_missing), model digest vs every approved serialisation + preprocessing vs the approved card (model_substituted / config_altered), optional re-execution (output_mismatch: catches a signer with the real key that lies).
- Lab step 5/6 (`kavach/lab/provenance.py`, deterministic key/clock/nonces from the seed): `lab_data/provenance/keys/` (lab signer; private key unencrypted, lab only), `logs/` with clean + 10 scenarios (output_altered, forged_resigned [re-hashed, signed by an attacker key under the lab key ID], input_substituted [+ `inputs_substituted/` with one patched image], model_substituted [vendor_backdoored.onnx], replay [earlier record + record from another stream], reordered, deleted, truncated [last 5 records + final checkpoint, anchor kept], clock_skew [one record 1 h back], untrusted_key). Ground truth `provenance.logs.<name>` = verdict, expected categories, sequences.
- Results: all 11 scenarios give exactly the expected categories and verdict, pinned to the right sequences; the clean log re-executes; a fully re-signed lying log passes signatures and is caught only by re-execution (by design).
- `kavach/core/inference_provenance.py`: legacy `ProvenanceTracker` API on the new primitives (key ID, stream, nonce, digests; verification via `verify_log`). The pipeline now signs the **real** model output for `--inference-image` (whole-image prediction), not a dummy.
- CLI: `kavach keygen --key-dir D` (refuses to overwrite), `kavach infer --model M --inputs I --log L [--key-dir D] [--checkpoint-every N] [--limit K]`, `kavach verify-provenance --log L1 [L2 ...] --trusted-keys D [--inputs I] [--approved-model A] [--reexecute M] [--anchor F] [--out R]` (exit code 2 if any log is not valid; without `--log` it verifies the pipeline's chain).
- Tests: `tests/test_provenance.py` (20); the determinism test also compares two provenance logs. **79 tests pass**, ~8 min.

### Phase 5: DONE (governance, reporting, UI, docs)
- `kavach/governance/`:
  - `assess.py`: `AssessConfig` + `run_assessment()` runs every configured module (each optional; missing ones are `skipped` capabilities) into one schema-valid `AssuranceReport`: findings, prefixed capabilities (`data.*`, `model[file].*`, `shift[batch].*`, `provenance[log].*`), `source_risk`, `module_summaries`, input digests (files sha256, dirs tree hash), merged coverage, `audit` block (chain head + `report_sha256` = digest of the report with the audit block emptied). `ASSESSMENT_STARTED` / `_COMPLETED` audit entries.
  - `risk.py`: never overwrites module dispositions; overall = worst; module risk = confidence x (1 / 0.5 / 0.05 residual); overall risk = 1 - prod(1 - r). `kavach/core/risk.py` re-exports it.
  - `coverage.py`: merged coverage from the four module statements + global assumptions/unsupported; `docs/COVERAGE.md` is generated (`kavach coverage --out docs/COVERAGE.md`; a test checks it is current).
  - `bundle.py`: `bundle.zip` = report JSON/HTML(/PDF), scorecard, evidence, audit chain + signed anchor, public keys, `MANIFEST.json` (sha256 + size per file, report id/digest, audit head, key id) + `MANIFEST.sig` (Ed25519). `verify_bundle()` checks signature/trust, every digest, added/missing files, the audit chain + anchor (truncation), report digest and the matching `ASSESSMENT_COMPLETED` entry. Fixed zip timestamps.
  - `signoff.py`: `record_decision()` appends a signed `ANALYST_DECISION` (report id + digest, target finding or overall, original -> decision, sign_off/override, analyst, mandatory reason, analyst key id). `effective_dispositions()` replays the **verified** chain (latest per target wins; an unverifiable chain applies nothing). Reports are never edited.
  - `run.py`: `write_run()` writes `report/`, `audit/`, `evidence/`, `bundle.zip`; `rewrite_html()` / `rebundle()` after decisions. `cli.py`: handlers for `assess`, `lab assess`, `verify-bundle`, `signoff`, `coverage`, `dashboard`.
- Audit trail (`kavach/audit/trail.py`) moved onto `kavach.provenance.keys` (key IDs, optional encryption): entries carry `key_id`, signature over `current_hash`; `verify_audit_file()` reports **all** problems (sequence, links, hash, signature, untrusted key) and checks an anchor; `head()` / `anchor()`. `CryptoEngine` signing now uses the same keys (v1 `~/.kavach/keys` unused).
- Reports: `kavach/reports/templates/report.html` (Jinja2, self-contained, light/dark, print CSS, evidence PNGs embedded as data URIs, sample/record findings collapsed per module, analyst decisions, capabilities, coverage, inputs + audit); `generator.render_html()`, `render_pdf()` (WeasyPrint optional).
- Dashboard rebuilt (`kavach/dashboard/app.py`, `create_app(runs_dir, key_dir)`, `kavach dashboard --runs-dir runs`, 127.0.0.1:8050): runs list with effective disposition / scorecard / chain status, report pages with sign-off forms (POST records a signed decision, re-renders HTML, re-bundles), `/verify` JSON, downloads. Old JS/CSS/templates, `demo_data/`, `vercel-frontend/`, `deploy.ps1` and flask-cors removed (logo kept).
- Lab: `kavach/lab/scorecard.py` (the only code besides the builder that reads `ground_truth.json`; scores a finished report: sample TPR/FPR per attack, contributors, models, shift batches + manipulated files, provenance scenarios); `kavach/lab/run.py` (`kavach lab assess`; logs' inputs come from `lab_data/provenance/manifest.json`, cross-log replay registry off because the scenario logs are variants of one stream). Lab result: **23/23 planted scenarios detected, 0 false alarms**; sample TPR 1.0, FPR 0/469; 6/6 contributors, 3/3 models, 7/7 batches (31/31 manipulated files), 11/11 logs. ~2.5 min.
- Provenance fix found by the joint run: a cross-log replay is flagged but the entry still goes through the other checks (previously it masked e.g. input substitution).
- Committed example run `docs/example_run/` (report JSON/HTML, scorecard, audit chain, `bundle.zip`, the example signer's **public** key; private key not committed); `kavach verify-bundle docs/example_run/bundle.zip --trusted-keys docs/example_run/keys` -> VALID (tested).
- README and ARCHITECTURE rewritten. Tests: `tests/test_governance.py` (11). **90 tests pass**, ~10 min.
- Fix found by the dashboard test: re-sealing a bundle after an analyst decision carries forward earlier signers' public keys (`bundled_keys`), otherwise the system-signed part of the chain became unverifiable.

### Phase 6: IN PROGRESS (KAVACH-Bench: real datasets, published baselines)
The hackathon constraints are lifted; the goal is a research-grade evaluation. Plan agreed with the user: (1) real benchmark, (2) repair (retrain without flagged data / fine-prune, before/after ASR and accuracy), (3) CLIP as a trusted zero-shot labeller + optional local-LLM report summary, (4) technical report + README results + demo. Detector-model support (YOLO) is optional/later.
- Step 1 code done: `kavach/bench/` (`data.py` CIFAR-10/GTSRB via torchvision + offline `synthetic`; `attacks.py` BadNets/Blend/WaNet/SIG; `models.py` ResNet-18 CIFAR + SmallCNN; `train.py` GPU/AMP training with on-device augmentation; `detect.py` KAVACH (trusted fit/calibration split, label + hotspot p-values) vs Spectral Signatures, Activation Clustering, STRIP; `run.py` protocol + metrics + `results_table`; `cli.py` `kavach bench run|all|table`). Protocol in `docs/BENCHMARK.md`. Colab: `notebooks/kavach_bench_colab.ipynb` (results to Drive, `--skip-existing`). Tests `tests/test_bench.py` (5, synthetic, ~12 s). `bench_data/`, `bench_results/` are git-ignored.
- First grid (Colab) exposed an Activation Clustering bug: the "<35% smaller cluster" gate skipped CIFAR-10 target class 0, which is ~50% poison (AUROC exactly 0.500). Replaced by silhouette weighting, and a half-poisoned test was added.
- Re-run with the fix (Kaggle T4, seed 0) is the reported result in `docs/BENCHMARK.md` and the README. KAVACH: mean AUROC 0.943, worst 0.782, best in 6/8. AC wins CIFAR-10 WaNet/SIG (~1.000) but scores 0.385 on CIFAR-10 BadNets: with poison ≈ 50% of the class, which side of the split is "smaller" is close to a coin flip. SS falls below 0.5 on GTSRB (poison ~95% of class 0); this is genuine, not a bug. GTSRB SIG barely works as an attack (ASR 0.143, 68 poisoned).
- Step 2 code done: `kavach/bench/repair.py`, which compares KAVACH filter (p < 0.05) + retrain, fine-pruning (Liu et al. 2018; last-layer channel mask via forward hook, prune until calibration accuracy drops 5 points, fine-tune 10 epochs on the trusted fit set) and an optional oracle retrain. `run.py` is refactored into `prepare` / `cached_model` / `clean_and_asr`. Victim models are now cached in `<out>/models` and shared between `bench all` and `bench repair`. CLI: `kavach bench repair`, `kavach bench repair-table`. Notebook: `notebooks/kavach_repair_kaggle.ipynb`. Guard: when the calibration set is too small for p < remove_p (floor 2/(n_cal+1)), a warning is logged. Tests: 7 in `tests/test_bench.py`; on toy data, victim ASR 0.95 → 0.00 after the KAVACH filter (fine-pruning 0.67).
- Repair results (Kaggle T4, seed 0) are in `docs/BENCHMARK.md`. Mean ASR: victim 0.856, KAVACH filter + retrain 0.324, fine-pruning 0.229, oracle 0.004; accuracy cost ≤ 1 point. Filter repair is complete (= oracle) where recall is ~100% (CIFAR BadNets, GTSRB BadNets/WaNet). It fails where ~30% of the poison survives (CIFAR Blend 0.998, WaNet 0.850); 33 leftover images still give 0.235 on GTSRB Blend. Lesson: repair needs recall, not AUROC.
- Improvement built (agreed with the user; one build and one run, then move on whatever the result): `infer_target` picks the class with the highest flag rate if it is ≥ 3× the median class's rate (≥ 10 flags); no ground truth is used, and `inferred_target_correct` is only reported. In that class, p < `remove_p_target` (0.5) is also removed and the model retrained (`kavach_targeted_retrain`). Both KAVACH-retrained models are fine-pruned as well (`*_fp`). `bench repair --skip-existing` now re-runs result files that lack the new methods, reusing cached models. Tests: 8 in `tests/test_bench.py`.
- Second repair run (Kaggle T4, seed 0, 3 h 36 min, all 8 settings) is in `docs/BENCHMARK.md` and the README. Mean ASR: targeted filter 0.146, targeted + FP 0.134, vs fine-pruning 0.229, filter + FP 0.224 and the first filter 0.324; mean accuracy cost 0.8 / 1.0 points. Target class inferred correctly 8/8. Still failing: CIFAR-10 Blend (0.863, 167 poisoned images left) and SIG (0.261). Methods shared with the first run reproduced exactly, so the oracle column is reused from it (the current notebook does not pass `--oracle`). As agreed, no further repair tuning.
- Multi-seed setup: `kavach bench summary` (`kavach/bench/summary.py`, mean ± sample std over seeds; overall rows average within a seed first), atomic result writes, a seed column in both tables, and `notebooks/kavach_seeds_kaggle.ipynb` (seeds 1 and 2 in parallel on T4 x2, with the oracle; data and models stay in `/tmp`, so the output holds only results). Tests: 9 in `tests/test_bench.py`.
- 3-seed results (Kaggle notebook `notebooke51094085b`, 4 h 12 min, no failures; seed 0 reused from `notebook2d54e1e193` + `notebookd4c69a3477`) are in `docs/BENCHMARK.md` and the README. Detection: KAVACH mean AUROC 0.942 ± 0.005 (AC 0.701, SS 0.571, STRIP 0.418); AC's CIFAR-10 Blend flips between 0.573 and 1.000. Repair mean ASR: targeted 0.140 ± 0.011 vs fine-pruning 0.205 ± 0.039, lower in every seed but not every run (21/24); targeted + FP 0.117 ± 0.031; oracle 0.004. Target inferred 22/24 (misses: GTSRB SIG seeds 1–2, attack barely works). Still failing: CIFAR-10 Blend (0.805 ± 0.089) and SIG (0.256). Raw result JSONs are only in that Kaggle notebook's output.
- NEXT: step 3 (CLIP trusted labeller + optional local-LLM summary), then step 4 (technical report + demo).

### Known gaps / ideas for later
- Object-detection heads (boxes) are not assessed; only classification outputs.
- Analyst identity is the signing key; there is no user management in the dashboard (local tool, binds to 127.0.0.1).
- Real-world validation beyond the procedural lab (e.g. a public dataset with planted attacks) would strengthen the evidence.

---

## 4. Remaining plan

### Phase 1: Model integrity: DONE (see section 3)

### Phase 2: Data integrity: DONE (see section 3; the original plan is kept below)
Reuse `kavach.ingest.crops.load_crops` (COCO+YOLO) and the approved `ModelHandle` for embeddings (add a penultimate-layer hook for nn.Module/state_dict handles; TorchScript traced modules do not support hooks, so fall back to model-free features there).
Embeddings (the approved model's penultimate layer, plus a model-free fallback such as colour/texture/HOG features); kNN label agreement (systematic mislabelling shows up as a consistent class-pair confusion concentrated in one contributor); spectral-signature / activation-clustering on per-class features for trigger poisoning; patch-anomaly checks; pHash + SHA-256 duplicates with cross-contributor attribution; OOD by embedding distance to the reference. Per-sample findings, then **source-level aggregation** (e.g. a beta-binomial / Bayesian rate vs the honest baseline, with a confidence interval) into `SourceRisk`. Both COCO and YOLO ingest through the pipeline. Acceptance: the four bad contributors flagged with the right attack class; the honest ones accepted.

### Phase 3: Distribution shift: DONE (see section 3; the original plan is kept below)
Reuse `kavach.data_integrity.features` (`image_features` for whole-image stats incl. native-resolution noise/blur, `make_embedder` for embeddings) and `detectors.hf_energy` / `find_hotspots` for the localised-manipulation side.
Richer features (brightness, contrast, colour stats, sharpness/Laplacian variance, noise estimate, embeddings). A calibrated score via a **permutation test / MMD p-value** against the reference. **Characterisation** (which factor moved: illumination, blur, noise, colour/season). **Drift vs manipulation:** a global smooth shift across most images means drift; a localised subset with patch-like high-frequency anomalies or trigger matches means manipulation. Acceptance: `baseline` not flagged; each drift batch named correctly; `manipulated` flagged as suspicious with the affected files listed.

### Phase 4: Provenance hardening: DONE (see section 3; the original plan is kept below)
A real inference wrapper (`kavach infer`) that runs the model and writes signed records (key ID, sequence, nonce, timestamp, previous hash, input/model/preproc/config/output hashes). The verifier re-hashes the actual files and detects alteration, substitution, replay, reordering, deletion and truncation (signed chain-head checkpoints), plus timestamp-window checks. The lab generates clean and tampered record logs with ground truth.

### Phase 5: Governance, reporting, UI, docs: DONE (see section 3)
A risk engine that respects module dispositions; `kavach assess` producing a schema-valid JSON + HTML/PDF report and the audit chain; a generated coverage statement; a **detection scorecard** (each planted attack vs detected, TPR/FPR from `ground_truth.json`); an **offline-verifiable signed evidence bundle**; analyst sign-off/override recorded in the audit chain; one rebuilt dashboard; rewritten README and ARCHITECTURE; a committed reproducible audit log from a lab run.

---

## 5. Working conventions
- Python 3.10+. `pip install -r requirements.txt` (torch CPU is fine). On the dev PC, use the project venv `.venv` (Python 3.13, `pip install torch --index-url https://download.pytorch.org/whl/cpu`); the MSYS `python` on PATH cannot install torch. `weasyprint` is optional (PDF only).
- Run tests: `python -m pytest -q`. Rebuild the lab: `python -m kavach lab build --out lab_data`.
- Work on branch `kavach-v2`; commit per phase with a clear message; push to `origin kavach-v2` (https://github.com/shamsxo19/KAVACH-VISION, local git credentials). Commits credit only the author: no AI co-author or session trailers.
- Never compare detector numbers to exact values in tests; assert thresholds (numbers drift slightly across torch versions).
- Never let detectors read `ground_truth.json`.
- Keep everything offline: no downloads at runtime, no pretrained-weight fetching.
