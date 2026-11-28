# KAVACH-VISION detection scorecard

Report `KV-20261128-184131-662f18` scored against the lab ground truth.

**23/23 planted attack scenarios detected (100%); 0 false alarms on clean assets.**

## Training data: samples

| attack | planted | detected | TPR | false positives |
|---|---|---|---|---|
| backdoor_trigger | 33 | 33 | 1.0 | 0 |
| corrupt_file | 2 | 2 | 1.0 | 0 |
| label_flip | 21 | 21 | 1.0 | 0 |
| near_duplicate_flooding | 50 | 50 | 1.0 | 0 |
| out_of_distribution | 8 | 8 | 1.0 | 0 |
| systematic_mislabel | 17 | 17 | 1.0 | 0 |

Overall sample TPR 1.0; clean samples flagged 0/469 (FPR 0.0).

## Training data: contributors (6/6 correct)

| asset | role | expected | got | disposition | correct |
|---|---|---|---|---|---|
| alpha_unit | honest |  |  | ACCEPT | yes |
| bravo_vendor | honest |  |  | ACCEPT | yes |
| charlie_contractor | random_label_flip | label_flip | label_flip | QUARANTINE | yes |
| delta_contractor | systematic_mislabel | systematic_mislabel | systematic_mislabel | QUARANTINE | yes |
| echo_vendor | trigger_poisoning | backdoor_trigger | backdoor_trigger | QUARANTINE | yes |
| foxtrot_source | flooding_and_ood | near_duplicate_flooding, out_of_distribution | corrupt_file, near_duplicate_flooding, out_of_distribution | QUARANTINE | yes |

## Models (3/3 correct)

| asset | expected | got | confidence | access_level | correct |
|---|---|---|---|---|---|
| approved.torchscript.pt | approved_equivalent | approved_equivalent | 0.9 | white_box | yes |
| vendor_backdoored.torchscript.pt | backdoored | backdoored | 0.95 | white_box | yes |
| vendor_substituted.torchscript.pt | substituted | substituted | 0.99 | white_box | yes |

## Distribution shift (7/7 correct)

| asset | expected | got | p_value | correct |
|---|---|---|---|---|
| baseline | in_distribution | in_distribution | 0.4325674325674326 | yes |
| fog | benign_drift:haze_fog | benign_drift:haze_fog | 0.000999000999000999 | yes |
| manipulated | manipulation | manipulation | 0.000999000999000999 | yes |
| night | benign_drift:low_light | benign_drift:low_light | 0.000999000999000999 | yes |
| season_snow | benign_drift:colour_season | benign_drift:colour_season | 0.000999000999000999 | yes |
| sensor_blur | benign_drift:blur | benign_drift:blur | 0.000999000999000999 | yes |
| sensor_noise | benign_drift:sensor_noise | benign_drift:sensor_noise | 0.000999000999000999 | yes |

Manipulated files: 31/31 found (TPR 1.0), 0 false positives.

## Inference provenance (11/11 correct)

| asset | expected | got | correct |
|---|---|---|---|
| clean.jsonl | valid:- | valid:- | yes |
| clock_skew.jsonl | suspicious:timestamp_anomaly | suspicious:timestamp_anomaly | yes |
| deleted.jsonl | tampered:deletion | tampered:deletion | yes |
| forged_resigned.jsonl | tampered:record_tampered | tampered:record_tampered | yes |
| input_substituted.jsonl | tampered:input_substituted | tampered:input_substituted | yes |
| model_substituted.jsonl | tampered:model_substituted | tampered:model_substituted | yes |
| output_altered.jsonl | tampered:record_tampered | tampered:record_tampered | yes |
| reordered.jsonl | tampered:reordering | tampered:reordering | yes |
| replay.jsonl | tampered:replay | tampered:replay | yes |
| truncated.jsonl | tampered:truncation | tampered:truncation | yes |
| untrusted_key.jsonl | tampered:unknown_signing_key | tampered:unknown_signing_key | yes |

