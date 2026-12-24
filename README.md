# KAVACH-VISION

**Offline integrity assurance for computer-vision pipelines**: training data, models and inference
outputs from multiple contributors. Built for MoD / Indian Army (DGIS) Problem Statement 2,
*Trustworthy Computer Vision Integrity Assurance for Data, Models and Inference Outputs in
Multi-Contributor Pipelines*.

KAVACH-VISION does not build a detector. It **inspects** one: a contributed dataset, the trained
model and its inference records. It then produces an evidence-based, schema-valid assurance
report, a tamper-evident audit trail and a signed evidence bundle that can be verified offline.

| Requirement | What KAVACH-VISION does |
|---|---|
| 2.2.1 Training-data integrity | Per-sample checks for triggers, label flips, systematic mislabelling, near-duplicate flooding, OOD insertion and corrupt files, aggregated into a **calibrated per-contributor risk** (Beta posterior vs a baseline measured on trusted data) |
| 2.2.2 Model integrity | Hash identity, behavioural fingerprint, Neural-Cleanse-style trigger reconstruction (white-box) and a patch sweep (black-box), parameter statistics. Every result states the **access level, confidence and limitations** |
| 2.2.3 Inference provenance | `kavach infer` signs every output (Ed25519, key IDs, nonce, sequence, timestamps, input/model/preprocessing/config/output digests, checkpoints, chain-head anchor). The verifier re-hashes the real files and detects alteration, substitution, replay, reordering, deletion and truncation |
| 2.2.4 Distribution shift | A calibrated permutation (MMD) p-value, the condition that changed (low light, haze/fog, blur, sensor noise, colour/season) and **benign drift vs localised manipulation**, with the affected files listed |
| 2.2.5 Governance | Each flag has a reason, evidence, confidence, severity, asset and ACCEPT/REVIEW/QUARANTINE disposition. Signed audit chain, analyst sign-off and overrides recorded in the chain, a generated [coverage statement](docs/COVERAGE.md) and a signed evidence bundle |

Constraints met: fully offline, COCO and YOLO input, ONNX / TorchScript / PyTorch state_dict
models, no retraining, white-box methods fall back or report `unavailable` under black-box access,
and nothing is tied to one architecture or dataset.

## Install

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt   # weasyprint is optional (PDF only)
pip install -e . --no-deps
```

For an air-gapped machine, download the wheels on a connected machine with
`pip download -r requirements.txt -d wheels/`, then install with
`pip install --no-index --find-links wheels/ -r requirements.txt`.

## Quick start: the attack lab end to end

```bash
kavach lab build --out lab_data                 # ~1 min: datasets, models, field batches, signed logs, answer key
kavach lab assess --lab lab_data --out-dir runs/lab
kavach verify-bundle runs/lab/bundle.zip --trusted-keys ~/.kavach/provenance_keys
kavach dashboard --runs-dir runs                # http://127.0.0.1:8050
```

`runs/lab/` then holds:

- `report/assurance_report.json`: the report (schema in `schemas/`).
- `report/assurance_report.html`: a self-contained report with evidence images.
- `report/scorecard.md`: each planted attack vs what was detected.
- `audit/audit_chain.jsonl`: the signed audit chain.
- `bundle.zip`: the signed evidence bundle.

A committed example run (report, scorecard, bundle and public key) is in
[`docs/example_run/`](docs/example_run/).

## Using it on your own assets

```bash
# everything at once (every part is optional)
kavach assess --out-dir runs/mission42 \
  --dataset contributed/ --reference trusted_reference/ --approved-model approved.onnx \
  --model vendor_model.onnx --field batch_0601/ batch_0602/ \
  --log infer_0601.jsonl=batch_0601/ --trusted-keys keys/ --reexecute

# or one module at a time
kavach scan-data  --dataset contributed/ --trusted-model approved.pt --reference trusted_reference/
kavach scan-model --model vendor_model.onnx --reference-model approved.onnx --reference-battery trusted_reference/ [--black-box]
kavach scan-shift --reference-dataset trusted_reference/ --operational-dataset batch_0601/ batch_0602/
kavach keygen --key-dir keys/          # set KAVACH_KEY_PASSPHRASE to encrypt the private key
kavach infer  --model approved.onnx --inputs batch_0601/ --log infer_0601.jsonl --key-dir keys/
kavach verify-provenance --log infer_0601.jsonl --trusted-keys keys/ --inputs batch_0601/ --approved-model approved.onnx
kavach signoff --run-dir runs/mission42 --decision ACCEPT --analyst "Capt. A" --reason "..." [--finding ID]
kavach coverage --out docs/COVERAGE.md
```

The inputs are:

- **Datasets:** COCO (`annotations.json` + `images/`) or YOLO (`images/`, `labels/`, `data.yaml`).
  Contributors come from per-image `contributor` fields or a `sources.json` file.
- **Models:** classifiers on annotated-object crops, with the preprocessing declared in a
  `<model>.model.json` card or passed on the command line.

## KAVACH-Bench: real datasets vs published defenses

Poisoned-training-sample detection on CIFAR-10 and GTSRB (ResNet-18, 10% poison rate, target
class 0, 3 seeds), compared with Spectral Signatures, Activation Clustering and STRIP. The table
shows the mean AUROC over seeds; standard deviations, TPR at 5% FPR, every seed and caveats are in
[docs/BENCHMARK.md](docs/BENCHMARK.md).

| Attack | CIFAR-10: KAVACH | best baseline | GTSRB: KAVACH | best baseline |
|---|---|---|---|---|
| BadNets (patch) | **1.000** | 0.766 | **1.000** | 0.536 |
| Blend | **0.967** | 0.891 | **0.997** | 0.570 |
| WaNet (warp) | 0.946 | **0.999** | **0.997** | 0.524 |
| SIG (clean-label) | 0.772 | **1.000** | **0.856** | 0.718 |

Mean AUROC over the 8 settings: KAVACH 0.942 ± 0.005, vs 0.701 / 0.571 / 0.418 for the baselines.
Every baseline falls below chance in at least one setting; KAVACH's worst is 0.772. KAVACH assumes
a small trusted clean set (10%), which the baselines do not use, and clean-label SIG is its known
weak spot.

**Repair.** KAVACH infers the attacker's target class from its own flags, filters that class more
strictly and retrains. Mean attack success rate (ASR) over the 8 settings, mean ± std over 3 seeds:

| | Poisoned | Fine-pruning | KAVACH targeted filter | + fine-pruning | Oracle (perfect filter) |
|---|---|---|---|---|---|
| Mean ASR | 0.841 ± 0.013 | 0.205 ± 0.039 | 0.140 ± 0.011 | **0.117 ± 0.031** | 0.004 ± 0.001 |
| Mean accuracy change | – | −0.003 | −0.006 | −0.008 | +0.001 |

The targeted filter has a lower mean ASR than fine-pruning in every seed, and removes the backdoor
(ASR ≤ 0.05) in 6 of 8 settings. CIFAR-10 Blend is **not** repaired (0.805 ± 0.089): the 106–167
poisoned images it misses, out of 4,500, keep the backdoor alive. CIFAR-10 SIG is only partly
repaired (0.256). Details and caveats are in
[docs/BENCHMARK.md](docs/BENCHMARK.md#repair-removing-the-backdoor).

## Lab results (seed 7)

| Module | Result |
|---|---|
| Data | 4/4 bad contributors quarantined with the right attack class, 2/2 honest accepted. 131/131 planted samples found, 0 false positives (white-box, black-box and model-free) |
| Model | Backdoored → QUARANTINE, trigger found at the bottom-right → `civilian_car`. Substituted → QUARANTINE. Approved → ACCEPT. The same verdicts hold in black-box mode, with lower confidence |
| Shift | `baseline` accepted. Night, fog, blur, noise and snow each named correctly. `manipulated` quarantined with 31/31 files listed |
| Provenance | All 11 log scenarios classified exactly (clean + 10 attacks) |

Tests: `python -m pytest -q` (90 tests, about 10 minutes on a laptop CPU).

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): the design, the modules and the decisions behind them.
- [docs/COVERAGE.md](docs/COVERAGE.md): supported attacks, assumptions, limitations, and what is not supported.
- [docs/HANDOFF.md](docs/HANDOFF.md): detailed build log per phase, including numbers and why each method was chosen.
- [schemas/assurance_report.schema.json](schemas/assurance_report.schema.json): the report schema.
