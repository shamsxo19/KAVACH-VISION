"""Single-record provenance used by the pipeline and dashboard (legacy API, new primitives).

The implementation lives in :mod:`kavach.provenance`: records carry a key ID, stream ID, sequence,
nonce, timestamp, previous hash, input / model / preprocessing / config / output digests, and an
Ed25519 signature over the record hash. Batch inference should use ``kavach infer`` instead, which
also writes checkpoints and the chain-head anchor.
"""
from __future__ import annotations

import json
import os
import secrets
import uuid

from kavach.provenance.keys import DEFAULT_KEY_DIR, SigningKey, TrustedKeys
from kavach.provenance.records import GENESIS, content_of, seal, sha256_bytes, sha256_obj, utc_now
from kavach.provenance.verify import verify_log


class ProvenanceTracker:
    def __init__(self, audit_logger, chain_file="provenance_chain.jsonl", key_dir: str = DEFAULT_KEY_DIR):
        self.audit_logger = audit_logger
        self.chain_file = os.path.join(audit_logger.log_dir, chain_file)
        self.key = SigningKey.load_or_create(key_dir)
        self.trusted = TrustedKeys()
        self.trusted.add(self.key.public)

    def _tail(self):
        last = None
        if os.path.exists(self.chain_file):
            with open(self.chain_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        last = json.loads(line)
        return last

    def _append(self, body: dict) -> dict:
        last = self._tail()
        entry = {**body, "stream_id": last["stream_id"] if last else uuid.uuid4().hex,
                 "sequence": last["sequence"] + 1 if last else 0, "timestamp": utc_now().isoformat(),
                 "nonce": secrets.token_hex(16), "key_id": self.key.key_id,
                 "previous_hash": last["record_hash"] if last else GENESIS}
        seal(entry, self.key)
        with open(self.chain_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def create_provenance_record(self, image_path, model_path, output_data, preproc_config=None, infer_config=None):
        """Bind an output to the exact input file, model file and configs (all hashed from disk)."""
        with open(image_path, "rb") as f:
            input_sha = sha256_bytes(f.read())
        with open(model_path, "rb") as f:
            model_sha = sha256_bytes(f.read())
        pre, cfg = preproc_config or {}, infer_config or {}
        if self._tail() is None:
            self._append({"type": "stream_start", "version": 1,
                          "model": {"file": os.path.basename(model_path), "sha256": model_sha},
                          "preprocessing": pre, "preprocessing_sha256": sha256_obj(pre), "inference_config": cfg,
                          "inference_config_sha256": sha256_obj(cfg), "inputs_root": None, "checkpoint_every": 0})
        rec = self._append({"type": "inference",
                            "input": {"file": os.path.basename(image_path), "sha256": input_sha, "bbox": None},
                            "model_sha256": model_sha, "preprocessing_sha256": sha256_obj(pre),
                            "inference_config_sha256": sha256_obj(cfg), "output": output_data,
                            "output_sha256": sha256_obj(output_data)})
        if self.audit_logger is not None:
            self.audit_logger.append(event_type="INFERENCE_PROVENANCE_GENERATED", actor="SYSTEM",
                                     asset_id=os.path.basename(image_path),
                                     payload={"record_hash": rec["record_hash"], "key_id": self.key.key_id,
                                              "sequence": rec["sequence"]})
        return rec

    def verify_provenance_record(self, record):
        """Check one record on its own: record hash, signature, and the output digest."""
        if sha256_obj(content_of(record)) != record.get("record_hash"):
            return {"valid": False, "reason": "Record hash mismatch (record altered)"}
        ok = self.trusted.verify(record.get("key_id"), str(record.get("record_hash")).encode(),
                                 str(record.get("signature")))
        if ok is None:
            return {"valid": False, "reason": f"Unknown signing key {record.get('key_id')}"}
        if not ok:
            return {"valid": False, "reason": "Invalid digital signature"}
        if record.get("type") == "inference" and sha256_obj(record.get("output")) != record.get("output_sha256"):
            return {"valid": False, "reason": "Output digest mismatch (output altered)"}
        return {"valid": True, "reason": "Record is internally consistent and signed by a trusted key"}

    def verify_provenance_chain(self):
        if not os.path.exists(self.chain_file):
            return {"status": "VALID", "message": "Provenance chain is empty.", "entries": 0}
        res = verify_log(self.chain_file, self.trusted, anchor=None)
        # an open single-record chain has no final checkpoint by design: that alone is not a failure
        bad = [f for f in res.findings if f.category not in ("truncation", "provenance_verified")]
        return {"status": "INVALID" if bad else "VALID", "entries": res.stats.get("entries", 0),
                "message": "; ".join(f.title for f in bad) or "Provenance chain is valid (open stream).",
                "findings": [f.model_dump(mode="json") for f in bad]}
