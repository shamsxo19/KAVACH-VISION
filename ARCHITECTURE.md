# KAVACH-VISION architecture

## Overview

```
                    ┌──────────────────────────── kavach assess / kavach lab assess ──────────────────────────┐
 contributed  ───►  │ data_integrity      per-sample detectors ─► Beta-binomial source aggregation ─► SourceRisk│
 COCO / YOLO        │ model_integrity     identity · fingerprint · NC-lite / patch sweep · params             │
 candidate model ─► │ distribution_shift  factors ─► MMD permutation p ─► conditions ─► drift vs manipulation  │
 field batches ───► │ provenance          signed JSONL streams ─► verifier (files, chain, keys, anchor)        │
 inference logs ──► │ governance          risk aggregation · report · coverage · bundle · sign-off            │
                    └─────────────┬───────────────────────────────────────────────┬──────────────────────────┘
                                  ▼                                               ▼
                AssuranceReport (JSON schema) + HTML/PDF        audit chain (Ed25519, hash-linked) + bundle.zip
```

Every detector emits `kavach.schema.Finding`: module, category, title, reason, asset, evidence
(summary, metrics, related files), severity, confidence, disposition, access level, method and
limitations. A check that cannot run emits a `CapabilityStatus` with status `unavailable` and the
reason; it never returns a made-up result.

## Packages

| Package | Role |
|---|---|
| `kavach/schema.py` | Pydantic report schema; `schemas/assurance_report.schema.json` is generated from it (a test checks it is current) |
| `kavach/ingest/crops.py` | COCO / YOLO → model-ready crops (identical for both formats); corrupt files reported, never fatal |
| `kavach/models/` | `load_model()` for TorchScript / ONNX / state_dict plus access level (white / grey / black / none); preprocessing from the model card |
| `kavach/data_integrity/` | Features by access tier (penultimate → logits → hand-crafted), SHA-256 / pHash+NCC duplicates attributed to the copier, OOD, label consistency vs trusted references, trigger hotspot mining, systematic vs random mislabel, Bayesian source aggregation |
| `kavach/model_integrity/` | Identity hash vs approved serialisations; behavioural fingerprint (battery + probes); Neural Cleanse-lite with a compactness rule; black-box patch sweep confirmed on held-out images; parameter statistics |
| `kavach/distribution_shift/` | 9 interpretable factors; RBF-MMD permutation test; factor effect sizes → named conditions; localised fine-scale anomaly vs coarse edge energy for manipulation |
| `kavach/provenance/` | Ed25519 keys with IDs (optionally encrypted); `ProvenanceWriter` streams (header, records, checkpoints, final checkpoint, signed anchor); `kavach infer`; `verify_log` |
| `kavach/audit/trail.py` | Signed, hash-chained audit log on the same keys; full verification and anchor (truncation) check |
| `kavach/governance/` | `run_assessment` (all modules → one report), risk aggregation that never overrides module dispositions, generated coverage, signed bundle, analyst sign-off |
| `kavach/reports/` | Self-contained HTML (evidence embedded), optional PDF via WeasyPrint |
| `kavach/dashboard/` | Local Flask app: list runs, read reports, record signed sign-offs and overrides, verify bundles |
| `kavach/lab/` | Reproducible attack lab (scenes, attacks, models, field batches, signed logs) plus the **scorecard**: the only code that reads `ground_truth.json` |

## Key design decisions

### Access levels and fallbacks

| Check | White-box | Black-box | None |
|---|---|---|---|
| Data features | penultimate activations | logits | hand-crafted HOG + colour |
| Model trigger search | Neural Cleanse-lite | 3 px patch sweep | unavailable |
| Model fingerprint | battery + probes, plus architecture signature | battery + probes | unavailable |
| Parameter statistics | yes | unavailable | yes (grey-box) |

Confidence drops with access: ×0.9 for logits and ×0.75 for model-free data checks, and ×0.85 for
query-only model checks.

### Calibration

Every rate threshold is measured on the trusted reference set rather than guessed:

- **Data:** the source baseline is the Jeffreys 95% upper bound of each detector's rate on the
  reference set.
- **Shift:** permutation p-values; on clean batches they spread from 0.2 to 0.99.
- **Manipulation:** the localised-anomaly rate is compared with the reference rate.

### What was learned on the lab

These are recorded in `docs/HANDOFF.md`:

- **Neural Cleanse:** a plain MAD outlier test gives a false positive on the clean model and
  misses the real backdoor. The decision rule is compactness + size + attack success, confirmed
  against the approved model.
- **Duplicates:** pHash alone collides on similar procedural scenes; a shifted-NCC check removes
  every false match.
- **OOD:** noise images look ordinary at 32×32, so OOD statistics are also computed at native
  resolution.
- **Snow vs patches:** snow scenes raise raw fine-scale peaks just as pasted patches do. The
  manipulation score is therefore a residual against coarse-scale edge energy.

### Governance

- **Module dispositions are final.** The risk engine only aggregates: the worst disposition wins,
  and risks combine as `1 − ∏(1 − rᵢ)`.
- **Analyst decisions never edit the report.** Each one is a signed `ANALYST_DECISION` entry in the
  run's audit chain. The effective disposition is computed from the verified chain, and an
  unverifiable chain applies no decisions.
- **Bundle contents:** report JSON/HTML, the audit chain and signed anchor, evidence images, the
  scorecard and public keys. `MANIFEST.json` lists the SHA-256 of every file and `MANIFEST.sig`
  holds the Ed25519 signature.
- **Bundle verification** needs only the zip and the trusted public key, and checks:
  - every file digest, with no files added or removed;
  - the audit chain and its anchor;
  - the report digest;
  - that the chain contains the `ASSESSMENT_COMPLETED` entry for this report.

### Keys

- `kavach.provenance.keys` stores Ed25519 keys as PKCS#8 PEM, encrypted when
  `KAVACH_KEY_PASSPHRASE` is set.
- The key ID is `SHA-256(raw public key)[:16]`.
- The default directory is `$KAVACH_KEY_DIR` or `~/.kavach/provenance_keys`.
- Verifiers take public keys only; a record or entry signed by an unknown key ID is rejected.

## Offline guarantees

- No network calls and no pretrained-weight downloads.
- The HTML report has no external assets.
- The dashboard binds to 127.0.0.1 by default.
- All lab content is procedurally generated and deterministic for a given seed and torch version.
