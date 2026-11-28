"""Offline-verifiable signed evidence bundle.

A bundle is a zip with the report (JSON + HTML), the audit chain and its signed anchor, evidence
images, the scorecard (lab runs) and the signer's public key, plus ``MANIFEST.json`` (SHA-256 and
size of every file, report ID / digest, audit head, key ID) and ``MANIFEST.sig`` (Ed25519 over the
canonical manifest). ``verify_bundle`` needs nothing but the zip and, ideally, the trusted public
key(s) obtained out of band.
"""
from __future__ import annotations

import json
import os
import zipfile
from datetime import datetime, timezone

from cryptography.hazmat.primitives import serialization

from kavach.audit.trail import AuditLogger, verify_audit_file
from kavach.provenance.keys import SigningKey, TrustedKeys, public_pem
from kavach.provenance.records import canonical, sha256_bytes

BUNDLE_VERSION = 1
_FIXED_TIME = (2020, 1, 1, 0, 0, 0)  # zip entry timestamps fixed so identical content gives identical bytes


def build_bundle(bundle_path: str, files: dict[str, str], key: SigningKey, report: dict, audit: AuditLogger,
                 extra_keys: dict[str, bytes] | None = None) -> dict:
    """``files``: archive name -> local path. The audit chain, anchor and public key(s) are added here.

    ``extra_keys`` (name -> PEM) carries forward keys of earlier signers, e.g. the system key when an
    analyst re-seals the bundle after a sign-off, so the whole audit chain stays verifiable."""
    anchor = audit.anchor()
    payload: dict[str, bytes] = {}
    for name, path in sorted(files.items()):
        with open(path, "rb") as f:
            payload[name] = f.read()
    with open(audit.log_file, "rb") as f:
        payload["audit/audit_chain.jsonl"] = f.read()
    payload["audit/anchor.json"] = json.dumps(anchor, indent=1, sort_keys=True).encode()
    for name, pem in (extra_keys or {}).items():
        payload[name] = pem
    payload[f"keys/{key.key_id}.pub.pem"] = public_pem(key.public)
    if audit.key.key_id != key.key_id:
        payload[f"keys/{audit.key.key_id}.pub.pem"] = public_pem(audit.key.public)
    manifest = {"bundle_version": BUNDLE_VERSION, "created": datetime.now(timezone.utc).isoformat(),
                "report_id": report.get("report_id"), "report_sha256": report.get("audit", {}).get("report_sha256"),
                "overall_disposition": report.get("overall_disposition"), "audit_head": anchor["head_hash"],
                "audit_entries": anchor["entries"], "key_id": key.key_id,
                "files": {n: {"sha256": sha256_bytes(b), "bytes": len(b)} for n, b in sorted(payload.items())}}
    sig = key.sign(canonical(manifest))
    os.makedirs(os.path.dirname(os.path.abspath(bundle_path)), exist_ok=True)
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, b in [("MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode()),
                        ("MANIFEST.sig", sig.encode())] + sorted(payload.items()):
            info = zipfile.ZipInfo(name, _FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, b)
    return manifest


def verify_bundle(bundle_path: str, trusted: TrustedKeys | None = None) -> dict:
    """Check signature, every file digest, the audit chain + anchor, and the report digest."""
    from kavach.governance.assess import report_digest
    from kavach.schema import AssuranceReport
    problems, notes = [], []
    with zipfile.ZipFile(bundle_path) as z:
        names = set(z.namelist())
        if not {"MANIFEST.json", "MANIFEST.sig"} <= names:
            return {"status": "INVALID", "problems": ["manifest or signature missing"], "notes": []}
        raw = z.read("MANIFEST.json")
        manifest = json.loads(raw)
        sig = z.read("MANIFEST.sig").decode().strip()
        bundled = TrustedKeys()
        for n in names:
            if n.startswith("keys/") and n.endswith(".pub.pem"):
                k = serialization.load_pem_public_key(z.read(n))
                bundled.add(k)
        if trusted is None or not trusted.keys:
            notes.append("no trusted keys supplied: verified against the bundled key "
                         f"{manifest.get('key_id')} (confirm this key ID out of band)")
            trusted = bundled
        ok = trusted.verify(manifest.get("key_id", ""), canonical(manifest), sig)
        if ok is None:
            problems.append(f"manifest signed by untrusted key {manifest.get('key_id')}")
        elif not ok:
            problems.append("manifest signature invalid")
        listed = set(manifest.get("files", {}))
        for n in sorted(listed):
            if n not in names:
                problems.append(f"missing file {n}")
            elif sha256_bytes(z.read(n)) != manifest["files"][n]["sha256"]:
                problems.append(f"file modified: {n}")
        extra = names - listed - {"MANIFEST.json", "MANIFEST.sig"}
        problems += [f"unlisted file added: {n}" for n in sorted(extra)]
        audit_res = None
        if "audit/audit_chain.jsonl" in names:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "chain.jsonl")
                with open(p, "wb") as f:
                    f.write(z.read("audit/audit_chain.jsonl"))
                anchor = json.loads(z.read("audit/anchor.json")) if "audit/anchor.json" in names else None
                chain_trust = TrustedKeys({**bundled.keys, **trusted.keys})
                audit_res = verify_audit_file(p, chain_trust, anchor)
            problems += [f"audit: {x}" for x in audit_res["problems"]]
        rep_name = next((n for n in sorted(names) if n.endswith("assurance_report.json")), None)
        if rep_name:
            rep = AssuranceReport.model_validate_json(z.read(rep_name))
            d = report_digest(rep)
            if d != manifest.get("report_sha256") or d != rep.audit.get("report_sha256"):
                problems.append("report digest does not match the manifest / its audit block")
            chain = [json.loads(line) for line in z.read("audit/audit_chain.jsonl").decode().splitlines() if line.strip()]
            if not any(e.get("type") == "ASSESSMENT_COMPLETED" and e["payload"].get("report_sha256") == d for e in chain):
                problems.append("audit chain has no ASSESSMENT_COMPLETED entry for this report")
    return {"status": "INVALID" if problems else "VALID", "problems": problems, "notes": notes,
            "report_id": manifest.get("report_id"), "key_id": manifest.get("key_id"),
            "files": len(listed), "audit_entries": audit_res["entries"] if audit_res else 0}


def bundled_keys(bundle_path: str) -> dict[str, bytes]:
    """Public keys (archive name -> PEM) carried by an existing bundle."""
    if not os.path.exists(bundle_path):
        return {}
    with zipfile.ZipFile(bundle_path) as z:
        return {n: z.read(n) for n in z.namelist() if n.startswith("keys/") and n.endswith(".pub.pem")}
