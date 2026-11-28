"""Detection scorecard: score an assurance report against the lab's ``ground_truth.json``.

This is the *only* place outside the lab builder that reads the answer key, and it only reads the
finished report: detectors never see ground truth.
"""
from __future__ import annotations

import json
import os

ROLE_ATTACKS = {"honest": set(), "random_label_flip": {"label_flip"}, "systematic_mislabel": {"systematic_mislabel"},
                "trigger_poisoning": {"backdoor_trigger"},
                "flooding_and_ood": {"near_duplicate_flooding", "out_of_distribution"}}
SAMPLE_ALIAS = {"exact_duplicate": "near_duplicate_flooding"}
MODEL_VERDICT = {"approved": "approved_equivalent", "vendor_backdoored": "backdoored",
                 "vendor_substituted": "substituted"}
DRIFT_CONDITION = {"night": "low_light", "fog": "haze_fog", "sensor_blur": "blur", "sensor_noise": "sensor_noise",
                   "season_snow": "colour_season"}


def _rate(a, b):
    return round(a / b, 4) if b else None


def score_report(report: dict, truth: dict) -> dict:
    mods = report.get("module_summaries", {})
    findings = report.get("findings", [])
    card: dict = {"report_id": report.get("report_id"), "sections": {}}
    planted = detected = false_alarms = 0

    # ---------------------------------------------------------------- data: samples
    if "data_integrity" in mods:
        pred: dict[str, set] = {}
        for f in findings:
            if f["module"] == "data_integrity" and f["asset"]["type"] == "sample":
                pred.setdefault(f["asset"]["id"], set()).add(f["category"])
        per: dict = {}
        clean = clean_flagged = 0
        for fn, s in truth["samples"].items():
            t = {SAMPLE_ALIAS.get(a, a) for a in s["attacks"]}
            p = pred.get(fn, set())
            if not t:
                clean += 1
                clean_flagged += bool(p)
            for a in t:
                d = per.setdefault(a, {"planted": 0, "detected": 0})
                d["planted"] += 1
                d["detected"] += a in p
            for a in p - t:
                per.setdefault(a, {"planted": 0, "detected": 0}).setdefault("false_positives", 0)
                per[a]["false_positives"] = per[a].get("false_positives", 0) + 1
        for d in per.values():
            d["tpr"] = _rate(d["detected"], d["planted"])
        sp = sum(d["planted"] for d in per.values())
        sd = sum(d["detected"] for d in per.values())
        card["sections"]["data_samples"] = {"per_attack": per, "planted": sp, "detected": sd, "tpr": _rate(sd, sp),
                                            "clean_samples": clean, "clean_flagged": clean_flagged,
                                            "fpr": _rate(clean_flagged, clean)}
        # contributors
        rows = {}
        for c, role in truth["contributors"].items():
            exp = ROLE_ATTACKS.get(role, set())
            got = mods["data_integrity"]["sources"].get(c, {})
            got_set = set(got.get("attack_classes", []))
            ok = (got.get("disposition") == "ACCEPT") if not exp else (exp <= got_set
                                                                       and got.get("disposition") == "QUARANTINE")
            rows[c] = {"role": role, "expected": sorted(exp), "got": sorted(got_set),
                       "disposition": got.get("disposition"), "correct": ok}
            planted += len(exp)
            detected += len(exp & got_set)
            false_alarms += len(got_set) if not exp else 0
        card["sections"]["contributors"] = {"rows": rows, "correct": sum(r["correct"] for r in rows.values()),
                                            "total": len(rows)}

    # ---------------------------------------------------------------- models
    if "model_integrity" in mods:
        rows = {}
        for fname, r in mods["model_integrity"]["models"].items():
            name = fname.split(".")[0]
            exp = MODEL_VERDICT.get(name)
            rows[fname] = {"expected": exp, "got": r["verdict"], "confidence": r["confidence"],
                           "access_level": r["access_level"], "correct": r["verdict"] == exp}
            if exp and exp != "approved_equivalent":
                planted += 1
                detected += r["verdict"] == exp
            elif exp == "approved_equivalent":
                false_alarms += r["disposition"] != "ACCEPT"
        card["sections"]["models"] = {"rows": rows, "correct": sum(r["correct"] for r in rows.values()),
                                      "total": len(rows)}

    # ---------------------------------------------------------------- shift
    if "distribution_shift" in mods:
        rows = {}
        man_tp = man_fp = man_total = 0
        flagged: dict[str, set] = {}
        for f in findings:
            if f["category"] == "localised_manipulation":
                b, _, fn = f["asset"]["id"].partition("/")
                flagged.setdefault(b, set()).add(fn)
        for b, r in mods["distribution_shift"]["batches"].items():
            t = truth["field_batches"].get(b)
            if t is None:
                continue
            if t["kind"] == "in_distribution":
                ok = r["verdict"] == "in_distribution"
                exp = "in_distribution"
                false_alarms += not ok
            elif t["kind"] == "benign_drift":
                exp = f"benign_drift:{DRIFT_CONDITION.get(b)}"
                ok = r["verdict"] == "benign_drift" and r["conditions"][:1] == [DRIFT_CONDITION.get(b)]
                planted += 1
                detected += ok
            else:
                exp = "manipulation"
                ok = r["verdict"] in ("manipulation", "drift_and_manipulation")
                planted += 1
                detected += ok
            truth_files = set(t["manipulated_files"])
            got = flagged.get(b, set())
            man_total += len(truth_files)
            man_tp += len(truth_files & got)
            man_fp += len(got - truth_files)
            rows[b] = {"expected": exp, "got": r["verdict"] + (":" + ",".join(r["conditions"]) if r["conditions"] else ""),
                       "p_value": r["p_value"], "correct": ok}
        card["sections"]["shift"] = {"rows": rows, "correct": sum(r["correct"] for r in rows.values()),
                                     "total": len(rows), "manipulated_files": {"planted": man_total, "detected": man_tp,
                                                                               "false_positives": man_fp,
                                                                               "tpr": _rate(man_tp, man_total)}}

    # ---------------------------------------------------------------- provenance
    if "inference_provenance" in mods and "provenance" in truth:
        rows = {}
        for log, r in mods["inference_provenance"]["logs"].items():
            t = truth["provenance"]["logs"].get(log.replace(".jsonl", ""))
            if t is None:
                continue
            ok = r["verdict"] == t["verdict"] and set(r["categories"]) == set(t["expected"])
            rows[log] = {"expected": f"{t['verdict']}:{','.join(t['expected']) or '-'}",
                         "got": f"{r['verdict']}:{','.join(r['categories']) or '-'}", "correct": ok}
            if t["expected"]:
                planted += 1
                detected += ok
            else:
                false_alarms += not ok
        card["sections"]["provenance"] = {"rows": rows, "correct": sum(r["correct"] for r in rows.values()),
                                          "total": len(rows)}

    card["summary"] = {"planted_scenarios": planted, "detected": detected, "detection_rate": _rate(detected, planted),
                       "false_alarms_on_clean_assets": false_alarms}
    return card


def scorecard_markdown(card: dict) -> str:
    s = card["summary"]
    out = ["# KAVACH-VISION detection scorecard", "", f"Report `{card['report_id']}` scored against the lab ground truth.",
           "", f"**{s['detected']}/{s['planted_scenarios']} planted attack scenarios detected "
               f"({(s['detection_rate'] or 0):.0%}); {s['false_alarms_on_clean_assets']} false alarms on clean assets.**",
           ""]
    sec = card["sections"]
    if "data_samples" in sec:
        d = sec["data_samples"]
        out += ["## Training data: samples", "", "| attack | planted | detected | TPR | false positives |",
                "|---|---|---|---|---|"]
        for a, v in sorted(d["per_attack"].items()):
            out.append(f"| {a} | {v['planted']} | {v['detected']} | {v['tpr'] if v['tpr'] is not None else '-'} | "
                       f"{v.get('false_positives', 0)} |")
        out += ["", f"Overall sample TPR {d['tpr']}; clean samples flagged {d['clean_flagged']}/{d['clean_samples']} "
                    f"(FPR {d['fpr']}).", ""]
    for key, title, cols in [("contributors", "Training data: contributors", ("role", "expected", "got", "disposition")),
                             ("models", "Models", ("expected", "got", "confidence", "access_level")),
                             ("shift", "Distribution shift", ("expected", "got", "p_value")),
                             ("provenance", "Inference provenance", ("expected", "got"))]:
        if key not in sec:
            continue
        v = sec[key]
        out += [f"## {title} ({v['correct']}/{v['total']} correct)", "",
                "| asset | " + " | ".join(cols) + " | correct |", "|---" * (len(cols) + 2) + "|"]
        for name, r in v["rows"].items():
            vals = [", ".join(x) if isinstance(x, list) else str(x) for x in (r.get(c) for c in cols)]
            out.append(f"| {name} | " + " | ".join(vals) + f" | {'yes' if r['correct'] else '**NO**'} |")
        if key == "shift":
            m = v["manipulated_files"]
            out += ["", f"Manipulated files: {m['detected']}/{m['planted']} found (TPR {m['tpr']}), "
                        f"{m['false_positives']} false positives."]
        out.append("")
    return "\n".join(out)


def load_truth(lab_dir: str) -> dict:
    with open(os.path.join(lab_dir, "ground_truth.json"), encoding="utf-8") as f:
        return json.load(f)
