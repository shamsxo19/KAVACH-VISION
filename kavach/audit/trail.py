"""Tamper-evident audit trail: an append-only, hash-chained, Ed25519-signed JSON Lines log.

Each entry: sequence, timestamp, type, actor, asset, payload, previous_hash, key_id,
current_hash = SHA-256(canonical JSON of the rest), signature = Ed25519 over current_hash.
Keys come from :mod:`kavach.provenance.keys` (key IDs, optional passphrase encryption). ``anchor()``
returns the signed chain head so a copy kept elsewhere makes tail truncation detectable.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from kavach.provenance.keys import DEFAULT_KEY_DIR, SigningKey, TrustedKeys
from kavach.provenance.records import canonical, sha256_obj

GENESIS = "GENESIS"


class AuditLogger:
    def __init__(self, log_dir="logs", chain_file="audit_chain.jsonl", key: SigningKey | None = None,
                 key_dir: str | None = None):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, chain_file)
        self.key = key or SigningKey.load_or_create(key_dir or DEFAULT_KEY_DIR)
        self._last = None
        self._loaded = False

    # ------------------------------------------------------------------ writing
    @staticmethod
    def _content(entry):
        return {k: v for k, v in entry.items() if k not in ("current_hash", "signature")}

    def _get_last_entry(self):
        if not self._loaded:
            self._last = None
            if os.path.exists(self.log_file):
                with open(self.log_file, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            try:
                                self._last = json.loads(line)
                            except json.JSONDecodeError:
                                pass
            self._loaded = True
        return self._last

    def append(self, event_type, actor, asset_id, payload):
        last = self._get_last_entry()
        entry = {"sequence": last["sequence"] + 1 if last else 0,
                 "timestamp": datetime.now(timezone.utc).isoformat(), "type": event_type, "actor": actor,
                 "asset": asset_id, "payload": json.loads(json.dumps(payload, default=str)),
                 "previous_hash": last["current_hash"] if last else GENESIS, "key_id": self.key.key_id}
        entry["current_hash"] = sha256_obj(self._content(entry))
        entry["signature"] = self.key.sign(entry["current_hash"].encode())
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        self._last, self._loaded = entry, True
        return entry

    def log_event(self, event_type, asset_id, description, confidence, recommendation, evidence):
        """Legacy wrapper."""
        return self.append(event_type, "KAVACH_SYSTEM", asset_id, {"description": description, "confidence": confidence,
                                                                    "recommendation": recommendation,
                                                                    "evidence": evidence})

    # ------------------------------------------------------------------ head / anchor
    def head(self) -> dict:
        last = self._get_last_entry()
        return {"entries": last["sequence"] + 1 if last else 0, "last_sequence": last["sequence"] if last else -1,
                "head_hash": last["current_hash"] if last else GENESIS, "key_id": self.key.key_id,
                "log": os.path.basename(self.log_file)}

    def anchor(self) -> dict:
        a = {**self.head(), "type": "audit_anchor", "timestamp": datetime.now(timezone.utc).isoformat()}
        a["signature"] = self.key.sign(canonical(a))
        return a

    def public_key_pem(self) -> bytes:
        from kavach.provenance.keys import public_pem
        return public_pem(self.key.public)

    # ------------------------------------------------------------------ verification
    def verify_chain(self, trusted: TrustedKeys | None = None, anchor: dict | None = None):
        return verify_audit_file(self.log_file, trusted or self._self_trust(), anchor)

    def _self_trust(self) -> TrustedKeys:
        t = TrustedKeys()
        t.add(self.key.public)
        return t

    def get_events(self, limit=100, reverse=True):
        entries = _read(self.log_file)
        if reverse:
            entries.reverse()
        return entries[:limit]

    def export(self, filepath):
        if not os.path.exists(self.log_file):
            return False
        with open(filepath, "w", encoding="utf-8") as out:
            json.dump(_read(self.log_file), out, indent=2)
        return True


def _read(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def verify_audit_file(path: str, trusted: TrustedKeys, anchor: dict | None = None) -> dict:
    """Verify every entry (not just up to the first failure). Status VALID / INVALID."""
    if not os.path.exists(path):
        return {"status": "VALID", "message": "Chain is empty.", "entries": 0, "problems": []}
    problems, entries = [], []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                problems.append(f"line {ln}: corrupted JSON")
    prev, expected = GENESIS, 0
    for e in entries:
        s = e.get("sequence")
        if s != expected:
            problems.append(f"sequence {s}: expected {expected} (deleted or reordered entries)")
        if e.get("previous_hash") != prev:
            problems.append(f"sequence {s}: broken hash link")
        h = sha256_obj(AuditLogger._content(e))
        if h != e.get("current_hash"):
            problems.append(f"sequence {s}: content modified (hash mismatch)")
        ok = trusted.verify(str(e.get("key_id")), str(e.get("current_hash")).encode(), str(e.get("signature")))
        if ok is None:
            problems.append(f"sequence {s}: signed by untrusted key {e.get('key_id')}")
        elif not ok:
            problems.append(f"sequence {s}: invalid signature")
        prev, expected = e.get("current_hash"), (s if isinstance(s, int) else expected) + 1
    if anchor is not None:
        body = {k: v for k, v in anchor.items() if k != "signature"}
        if not trusted.verify(str(anchor.get("key_id")), canonical(body), str(anchor.get("signature"))):
            problems.append("anchor signature invalid")
        elif anchor["last_sequence"] >= len(entries):
            problems.append(f"truncated: anchor records {anchor['entries']} entries, log has {len(entries)}")
        elif entries and entries[anchor["last_sequence"]].get("current_hash") != anchor["head_hash"]:
            problems.append("entry at the anchored head differs from the anchor")
    return {"status": "INVALID" if problems else "VALID", "entries": len(entries), "problems": problems,
            "message": problems[0] if problems else "Chain is completely valid.",
            "head_hash": entries[-1]["current_hash"] if entries else GENESIS}
