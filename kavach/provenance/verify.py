"""Verify a signed inference log against the actual files (problem statement 2.2.3).

Detects: record alteration (hash / signature), unknown signing keys, input substitution (re-hash of
the image on disk), model substitution (model digest vs the approved model's serialisations),
preprocessing / config changes, output mismatch (optional re-execution), replay (duplicate nonce or
record, records from another stream or log), reordering, deletion (sequence gaps + checkpoint
counts), tail truncation (missing final checkpoint; confirmed with the signed anchor), entries
appended after close, and timestamp anomalies (backwards, future, outside a declared window).
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from kavach.distribution_shift.assessor import list_images
from kavach.provenance.keys import TrustedKeys
from kavach.provenance.records import anchor_path as default_anchor_path, canonical, content_of, sha256_bytes, sha256_obj
from kavach.schema import (AccessLevel, Asset, AssetType, CapabilityStatus, CoverageStatement, Disposition, Evidence,
                           Finding, Module, Severity)

MAX_FUTURE_SKEW = timedelta(minutes=5)
QUARANTINE_CATEGORIES = {"record_tampered", "unknown_signing_key", "replay", "reordering", "deletion",
                         "chain_link_broken", "input_substituted", "model_substituted", "config_altered",
                         "output_mismatch", "missing_header", "chain_extension", "malformed_entry"}
_SEVERITY = {"record_tampered": Severity.CRITICAL, "unknown_signing_key": Severity.CRITICAL,
             "input_substituted": Severity.CRITICAL, "model_substituted": Severity.CRITICAL,
             "output_mismatch": Severity.CRITICAL, "config_altered": Severity.HIGH, "replay": Severity.HIGH,
             "reordering": Severity.HIGH, "deletion": Severity.HIGH, "truncation": Severity.HIGH,
             "chain_link_broken": Severity.HIGH, "chain_extension": Severity.HIGH, "missing_header": Severity.HIGH,
             "malformed_entry": Severity.HIGH, "input_missing": Severity.MEDIUM, "timestamp_anomaly": Severity.MEDIUM}


@dataclass
class ProvenanceAssessment:
    log: str
    stream_id: str | None
    verdict: str                     # valid | tampered | suspicious
    disposition: Disposition
    findings: list[Finding]
    capabilities: list[CapabilityStatus]
    stats: dict = field(default_factory=dict)

    @property
    def categories(self) -> set[str]:
        return {f.category for f in self.findings if f.disposition != Disposition.ACCEPT}

    def sequences(self, category: str) -> set[int]:
        out = set()
        for f in self.findings:
            if f.category == category:
                out.update(f.evidence.metrics.get("sequences", []))
        return out

    def to_dict(self) -> dict:
        return {"log": self.log, "stream_id": self.stream_id, "verdict": self.verdict,
                "disposition": self.disposition.value, "stats": self.stats,
                "capabilities": [c.model_dump(mode="json") for c in self.capabilities],
                "findings": [f.model_dump(mode="json") for f in self.findings]}


def _ts(s):
    try:
        t = datetime.fromisoformat(s)
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def approved_model_binding(approved_model: str) -> tuple[set[str], dict]:
    """Digests of every serialisation of the approved model and its declared preprocessing."""
    from kavach.model_integrity.assessor import approved_digests
    from kavach.models.loader import load_model
    h = load_model(approved_model)
    return set(approved_digests(h).values()), h.preprocessing


def verify_log(log_path: str, trusted: TrustedKeys, inputs_root: str | None = None, approved_model: str | None = None,
               anchor: str | None = "auto", reexecute_model: str | None = None,
               window: tuple[datetime, datetime] | None = None, now: datetime | None = None,
               registry: dict | None = None, audit_logger=None) -> ProvenanceAssessment:
    from kavach.models.preprocess import normalise_config
    name = os.path.basename(log_path)
    findings: list[Finding] = []
    caps: list[CapabilityStatus] = []
    now = now or datetime.now(timezone.utc)

    def add(category, title, reason, seqs, metrics=None, disp=None, conf=0.99, method="", limitations="", rid=None):
        disp = disp or (Disposition.QUARANTINE if category in QUARANTINE_CATEGORIES else Disposition.REVIEW)
        seqs = sorted(int(s) for s in seqs)
        findings.append(Finding(
            finding_id=f"PROV-{name[:16]}-{len(findings) + 1:03d}", module=Module.PROVENANCE, category=category,
            title=title, reason=reason,
            asset=Asset(type=AssetType.INFERENCE_RECORD, id=rid or (f"{name}#{seqs[0]}" if len(seqs) == 1 else name)),
            evidence=Evidence(summary=f"sequences {seqs}" if seqs else title, metrics={"sequences": seqs, **(metrics or {})}),
            severity=_SEVERITY.get(category, Severity.INFO), confidence=conf, disposition=disp,
            access_level=AccessLevel.NONE, method=method, limitations=limitations))

    # ---------------------------------------------------------------- parse + per-entry integrity
    entries = []  # (line, entry, ok, why)
    with open(log_path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
                assert isinstance(e, dict) and "record_hash" in e and "signature" in e and "sequence" in e
            except Exception:
                add("malformed_entry", f"Unparsable entry at line {ln}", "The line is not a complete signed entry.",
                    [], {"line": ln}, method="JSON parse")
                continue
            hash_ok = sha256_obj(content_of(e)) == e["record_hash"]
            sig = trusted.verify(str(e.get("key_id")), str(e["record_hash"]).encode(), str(e["signature"]))
            entries.append({"line": ln, "e": e, "hash_ok": hash_ok, "sig": sig})

    untrusted = [x for x in entries if x["sig"] is None]
    if untrusted:
        ids = sorted({str(x["e"].get("key_id")) for x in untrusted})
        add("unknown_signing_key", f"{len(untrusted)} entr{'y' if len(untrusted) == 1 else 'ies'} signed by an "
            f"untrusted key", f"key_id(s) {ids} are not in the verifier's trusted key set; these entries carry no "
            "authenticity.", [x["e"]["sequence"] for x in untrusted], {"key_ids": ids},
            method="Ed25519 key-ID lookup", rid=name if len(untrusted) > 1 else None)
    for x in entries:
        e = x["e"]
        if x["sig"] is None:
            continue
        if not x["hash_ok"] or not x["sig"]:
            what = []
            if e.get("type") == "inference":
                if sha256_obj(e.get("output")) != e.get("output_sha256"):
                    what.append("output")
                if not x["hash_ok"] and not what:
                    what.append("record fields")
            how = ("content no longer matches its record hash" if not x["hash_ok"]
                   else "record hash was recomputed but the signature does not verify (forgery)")
            add("record_tampered", f"Entry {e['sequence']} altered ({', '.join(what) or 'content'})",
                f"The {', '.join(what) or 'entry'} was changed after signing: {how}.", [e["sequence"]],
                {"line": x["line"], "hash_ok": x["hash_ok"], "signature_ok": bool(x["sig"]), "fields": what},
                method="SHA-256 record hash + Ed25519 signature")
    good_all = [x for x in entries if x["hash_ok"] and x["sig"]]
    caps.append(CapabilityStatus(capability="signature_and_hash", status="ran", access_level=AccessLevel.NONE,
                                 detail=f"{len(entries)} entries, {len(trusted.keys)} trusted key(s)"))
    if entries and not good_all and untrusted and len(untrusted) == len(entries):
        # nothing in the log is authentic: structural checks would only restate that
        caps.append(CapabilityStatus(capability="chain_order", status="skipped", access_level=AccessLevel.NONE,
                                     detail="no entry is signed by a trusted key"))
        res = ProvenanceAssessment(name, None, "tampered", Disposition.QUARANTINE, findings, caps,
                                   {"entries": len(entries), "records": 0, "valid_entries": 0,
                                    "key_ids": sorted({str(x['e'].get('key_id')) for x in entries})})
        if audit_logger is not None:
            audit_logger.append(event_type="PROVENANCE_VERIFICATION", actor="SYSTEM", asset_id=name,
                                payload={"verdict": res.verdict, "categories": sorted(res.categories), "stats": res.stats})
        return res

    # ---------------------------------------------------------------- header / stream
    header = next((x["e"] for x in good_all if x["e"].get("type") == "stream_start"), None)
    stream = header["stream_id"] if header else None
    if header is None:
        add("missing_header", "No valid stream header", "Without the signed stream_start entry the model / "
            "preprocessing binding cannot be checked.", [], method="stream structure")

    # ---------------------------------------------------------------- replay
    good, seen_nonce, seen_hash = [], {}, {}
    for x in good_all:
        e = x["e"]
        if stream and e["stream_id"] != stream:
            add("replay", f"Entry {e['sequence']} belongs to another stream",
                f"Validly signed entry from stream {e['stream_id'][:8]}... inserted into stream {stream[:8]}...: "
                "a record replayed from another log.", [e["sequence"]],
                {"line": x["line"], "foreign_stream": e["stream_id"], "nonce": e.get("nonce")},
                method="stream ID binding", rid=f"{name}@line{x['line']}")
            continue
        dup = seen_nonce.get(e.get("nonce")) or seen_hash.get(e["record_hash"])
        if dup is not None:
            add("replay", f"Entry {e['sequence']} replayed",
                f"Nonce / record already seen at line {dup['line']}: the same signed record was inserted again.",
                [e["sequence"]], {"line": x["line"], "first_line": dup["line"], "nonce": e.get("nonce")},
                method="nonce + record-hash uniqueness", rid=f"{name}@line{x['line']}")
            continue
        if registry is not None:
            prev = registry.get(e.get("nonce"))
            if prev is not None and prev[0] != os.path.abspath(log_path):
                # flagged, but the entry still goes through every other check (it is authentic, just reused)
                add("replay", f"Entry {e['sequence']} also appears in {os.path.basename(prev[0])}",
                    "The same nonce is present in another verified log: cross-log replay.", [e["sequence"]],
                    {"line": x["line"], "other_log": os.path.basename(prev[0]), "nonce": e.get("nonce")},
                    method="cross-log nonce registry", rid=f"{name}@line{x['line']}")
            else:
                registry[e.get("nonce")] = (os.path.abspath(log_path), e["sequence"])
        seen_nonce[e.get("nonce")] = x
        seen_hash[e["record_hash"]] = x
        good.append(x)
    caps.append(CapabilityStatus(capability="replay_detection", status="ran", access_level=AccessLevel.NONE,
                                 detail="nonce / record-hash uniqueness, stream binding"
                                        + (", cross-log registry" if registry is not None else "")))

    # ---------------------------------------------------------------- order, deletion, links
    seqs = [x["e"]["sequence"] for x in good]
    running, reordered = -1, []
    for s in seqs:
        if s < running:
            reordered.append(s)
        running = max(running, s)
    if reordered:
        add("reordering", f"{len(reordered)} entr{'y' if len(reordered) == 1 else 'ies'} out of order",
            "Signed sequence numbers do not increase in file order: records were moved.", reordered,
            {"file_order": seqs}, method="signed sequence numbers")
    by_seq = {x["e"]["sequence"]: x["e"] for x in good}
    claimed = {x["e"]["sequence"] for x in entries}
    top = max(claimed) if claimed else -1
    missing = [s for s in range(0, top + 1) if s not in claimed]
    if missing:
        add("deletion", f"{len(missing)} entr{'y' if len(missing) == 1 else 'ies'} deleted",
            f"Sequence numbers {missing} are absent between 0 and {top}: records were removed from the log.",
            missing, method="sequence gaps + hash links")
    broken = []
    for s, e in by_seq.items():
        p = by_seq.get(s - 1)
        if s > 0 and p is not None and p["record_hash"] != e["previous_hash"]:
            broken.append(s)
    if broken:
        add("chain_link_broken", f"Hash chain broken at {broken}",
            "previous_hash does not match the preceding valid entry although both are signed: the chain was "
            "spliced.", broken, method="hash chain")
    caps.append(CapabilityStatus(capability="chain_order", status="ran", access_level=AccessLevel.NONE,
                                 detail="sequence order, gaps, hash links, checkpoints"))

    # ---------------------------------------------------------------- checkpoints, truncation, anchor
    cps = [e for e in by_seq.values() if e.get("type") == "checkpoint"]
    final = next((e for e in cps if e.get("final")), None)
    n_inf = {s for s, e in by_seq.items() if e.get("type") == "inference"}
    for c in cps:
        expected = c["records"]
        present = len([s for s in claimed if s < c["sequence"] and (by_seq.get(s, {}).get("type") == "inference"
                                                                  or s not in by_seq)])
        if present != expected and not missing:
            add("deletion", f"Checkpoint {c['sequence']} count mismatch",
                f"Checkpoint says {expected} records precede it, the log has {present}.", [c["sequence"]],
                {"expected": expected, "present": present}, method="signed checkpoint counts")
    if final is not None:
        after = [s for s in by_seq if s > final["sequence"]]
        if after:
            add("chain_extension", "Entries after the final checkpoint",
                "The stream was closed, yet further signed entries follow it.", after, method="final checkpoint")
    anc_path = default_anchor_path(log_path) if anchor == "auto" else anchor
    anc = None
    if anc_path and os.path.exists(anc_path):
        with open(anc_path, encoding="utf-8") as f:
            anc = json.load(f)
        body = {k: v for k, v in anc.items() if k != "signature"}
        ok = trusted.verify(str(anc.get("key_id")), canonical(body), str(anc.get("signature")))
        if ok is None:
            anc = None   # anchor signed by an untrusted key: ignore it (reported via the entries' key IDs)
        elif not ok or (stream and anc.get("stream_id") != stream):
            add("record_tampered", "Anchor does not verify", "The chain-head anchor is not validly signed for this "
                "stream.", [], {"anchor": os.path.basename(anc_path)}, method="signed anchor")
            anc = None
    caps.append(CapabilityStatus(capability="truncation_detection", status="ran", access_level=AccessLevel.NONE,
                                 detail="final checkpoint" + (" + signed anchor" if anc else " (no anchor supplied)")))
    if anc is not None:
        if anc["last_sequence"] > top:
            lost = list(range(top + 1, anc["last_sequence"] + 1))
            add("truncation", f"Log truncated: {len(lost)} trailing entries removed",
                f"The signed anchor records the chain head at sequence {anc['last_sequence']} "
                f"({anc['records']} records); the log ends at {top}.", lost,
                {"anchor_last_sequence": anc["last_sequence"], "anchor_records": anc["records"],
                 "log_records": len(n_inf)}, disp=Disposition.QUARANTINE, method="signed chain-head anchor")
        elif anc["last_sequence"] in by_seq and by_seq[anc["last_sequence"]]["record_hash"] != anc["head_hash"]:
            add("chain_link_broken", "Chain head differs from the anchor", "The entry at the anchored sequence is "
                "not the one that was signed at close.", [anc["last_sequence"]], method="signed chain-head anchor")
    elif final is None:
        add("truncation", "Log not closed (no final checkpoint)",
            f"The log ends at sequence {top} without the signed final checkpoint: either the writer stopped "
            "abnormally or trailing records were removed. Supply the chain-head anchor to decide.", [top],
            disp=Disposition.REVIEW, conf=0.7, method="final checkpoint")

    # ---------------------------------------------------------------- timestamps
    prev_t, bad_t = None, []
    t0 = _ts(header["timestamp"]) if header else None
    for s in sorted(by_seq):
        t = _ts(by_seq[s].get("timestamp"))
        why = None
        if t is None:
            why = "unparsable"
        elif prev_t is not None and t < prev_t:
            why = f"earlier than the previous entry by {(prev_t - t).total_seconds():.0f} s"
        elif t > now + MAX_FUTURE_SKEW:
            why = "in the future"
        elif window and not (window[0] <= t <= window[1]):
            why = "outside the declared operating window"
        elif t0 is not None and t < t0:
            why = "before the stream started"
        if why:
            bad_t.append((s, why))
        if t is not None:
            prev_t = max(prev_t, t) if prev_t else t
    if bad_t:
        add("timestamp_anomaly", f"{len(bad_t)} timestamp anomal{'y' if len(bad_t) == 1 else 'ies'}",
            "; ".join(f"seq {s}: {w}" for s, w in bad_t) + ". Signed timestamps that run backwards or out of "
            "window indicate clock tampering or records produced elsewhere.", [s for s, _ in bad_t],
            {"details": {str(s): w for s, w in bad_t}}, conf=0.8, method="monotonic signed timestamps")
    caps.append(CapabilityStatus(capability="timestamp_checks", status="ran", access_level=AccessLevel.NONE,
                                 detail="monotonic, future skew 5 min" + (", declared window" if window else "")))

    # ---------------------------------------------------------------- re-hash inputs
    infs = [by_seq[s] for s in sorted(n_inf)]
    if inputs_root:
        img_dir, _, _ = list_images(inputs_root)
        subst, gone = [], []
        for e in infs:
            p = os.path.join(img_dir, e["input"]["file"])
            if not os.path.exists(p):
                gone.append(e["sequence"])
                continue
            with open(p, "rb") as fh:
                if sha256_bytes(fh.read()) != e["input"]["sha256"]:
                    subst.append((e["sequence"], e["input"]["file"]))
        if subst:
            add("input_substituted", f"{len(subst)} input image(s) changed since inference",
                "The image on disk no longer matches the digest bound into the signed record: the input was "
                "substituted or edited after the output was produced.", [s for s, _ in subst],
                {"files": [f for _, f in subst]}, method="SHA-256 re-hash of input files")
        if gone:
            add("input_missing", f"{len(gone)} input image(s) missing", "Inputs referenced by signed records are "
                "not present; their binding cannot be re-checked.", gone, conf=0.8, method="input re-hash")
        caps.append(CapabilityStatus(capability="input_rehash", status="ran", access_level=AccessLevel.NONE,
                                     detail=f"{len(infs)} inputs re-hashed against {inputs_root}"))
    else:
        caps.append(CapabilityStatus(capability="input_rehash", status="unavailable", access_level=AccessLevel.NONE,
                                     detail="no inputs directory supplied"))

    # ---------------------------------------------------------------- model / config binding
    if header:
        bad_bind = [e["sequence"] for e in infs if e.get("model_sha256") != header["model"]["sha256"]
                    or e.get("preprocessing_sha256") != header["preprocessing_sha256"]
                    or e.get("inference_config_sha256") != header["inference_config_sha256"]]
        if bad_bind:
            add("config_altered", "Records bound to a different model / config than the stream",
                "Their model, preprocessing or inference-config digests differ from the stream header.", bad_bind,
                method="per-record digest binding")
        if sha256_obj(header["preprocessing"]) != header["preprocessing_sha256"]:
            add("config_altered", "Header preprocessing digest mismatch", "", [header["sequence"]], method="digest")
    if approved_model and header:
        digests, pre = approved_model_binding(approved_model)
        if header["model"]["sha256"] not in digests:
            add("model_substituted", f"Outputs produced by a non-approved model ({header['model']['file']})",
                f"Model digest {header['model']['sha256'][:16]}... matches none of the approved model's "
                f"serialisations; all {len(infs)} outputs in this stream come from a substituted model.",
                [header["sequence"]], {"model": header["model"], "records_affected": len(infs)},
                method="model digest vs approved serialisations", rid=name)
        if normalise_config(header["preprocessing"]) != normalise_config(pre):
            add("config_altered", "Preprocessing differs from the approved model card",
                "The stream used a preprocessing configuration that is not the approved one.", [header["sequence"]],
                {"stream": header["preprocessing"], "approved": pre}, method="preprocessing binding", rid=name)
        caps.append(CapabilityStatus(capability="model_binding", status="ran", access_level=AccessLevel.NONE,
                                     detail="model digest + preprocessing vs approved model"))
    else:
        caps.append(CapabilityStatus(capability="model_binding", status="unavailable", access_level=AccessLevel.NONE,
                                     detail="no approved model supplied"))

    # ---------------------------------------------------------------- re-execution
    if reexecute_model and inputs_root and header:
        from kavach.models.loader import load_model
        from kavach.provenance.infer import outputs_match, reexecute
        h = load_model(reexecute_model)
        if h.digest != header["model"]["sha256"] and not (approved_model and header["model"]["sha256"] in digests
                                                          and h.digest in digests):
            caps.append(CapabilityStatus(capability="reexecution", status="skipped", access_level=AccessLevel.BLACK_BOX,
                                         detail="the supplied model is not the one the stream claims"))
        else:
            mism = []
            subst_seqs = {s for f in findings if f.category == "input_substituted" for s in f.evidence.metrics["sequences"]}
            for e in infs:
                if e["sequence"] in subst_seqs:
                    continue
                out = reexecute(h, inputs_root, e)
                if out is not None and not outputs_match(out, e["output"]):
                    mism.append(e["sequence"])
            if mism:
                add("output_mismatch", f"{len(mism)} signed output(s) not reproducible",
                    "Re-running the bound model on the bound input gives a different output: the signer recorded "
                    "something the model did not produce.", mism, method="re-execution")
            caps.append(CapabilityStatus(capability="reexecution", status="ran", access_level=AccessLevel.BLACK_BOX,
                                         detail=f"{len(infs)} outputs recomputed"))

    # ---------------------------------------------------------------- verdict
    bad = [f for f in findings if f.disposition == Disposition.QUARANTINE]
    review = [f for f in findings if f.disposition == Disposition.REVIEW]
    verdict = "tampered" if bad else "suspicious" if review else "valid"
    disp = Disposition.QUARANTINE if bad else Disposition.REVIEW if review else Disposition.ACCEPT
    if verdict == "valid":
        add("provenance_verified", f"{name}: {len(infs)} records verified",
            "Every entry is signed by a trusted key, hash-chained in order without gaps or replays, closed by a "
            "final checkpoint, and bound to the files supplied.", [], disp=Disposition.ACCEPT, conf=0.99,
            method="full chain verification", rid=name)
    stats = {"entries": len(entries), "records": len(infs), "valid_entries": len(good), "top_sequence": top,
             "final_checkpoint": final is not None, "anchor": os.path.basename(anc_path) if anc else None,
             "model": header["model"] if header else None, "key_ids": sorted({x['e'].get('key_id') for x in entries})}
    res = ProvenanceAssessment(name, stream, verdict, disp, findings, caps, stats)
    if audit_logger is not None:
        audit_logger.append(event_type="PROVENANCE_VERIFICATION", actor="SYSTEM", asset_id=name,
                            payload={"verdict": verdict, "categories": sorted(res.categories), "stats": stats})
    return res


def verify_logs(paths: list[str], trusted: TrustedKeys, **kw) -> list[ProvenanceAssessment]:
    """Verify several logs with a shared nonce registry (cross-log replay detection)."""
    registry: dict = {}
    return [verify_log(p, trusted, registry=registry, **kw) for p in paths]


def provenance_coverage() -> CoverageStatement:
    return CoverageStatement(
        supported_attacks=["Record alteration (output / fields), with or without recomputed hashes",
                           "Signatures by untrusted keys", "Input image substitution after inference",
                           "Model substitution (digest not an approved serialisation)",
                           "Preprocessing / inference-config changes", "Replay within a log and across logs",
                           "Reordering, deletion, splicing, appending after close",
                           "Tail truncation (final checkpoint; confirmed by the signed anchor)",
                           "Timestamp anomalies (backwards, future, outside window)",
                           "Unreproducible outputs (optional re-execution)"],
        assumptions=["The signing key is not compromised and verifiers hold the trusted public keys",
                     "The chain-head anchor is stored separately from the log (otherwise truncation is only REVIEW)",
                     "The inference host's clock is roughly correct when records are written"],
        known_limitations=["A compromised signer can sign false outputs; only re-execution catches that",
                           "Re-execution needs the same model and deterministic runtime (tolerance 1e-4)"],
        unsupported=["Key theft followed by complete re-signing of a forged log",
                     "Attacks before the input is hashed (e.g. a manipulated sensor feed)"])
