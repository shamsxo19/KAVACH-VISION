"""Signed, hash-chained inference records (JSON Lines).

A log is one *stream*: a signed ``stream_start`` header (model / preprocessing / inference-config
digests, key ID), then one ``inference`` entry per prediction, ``checkpoint`` entries every N
records, and a final checkpoint when the stream is closed. Every entry carries:

    stream_id, sequence (0, 1, 2, ... over all entries), timestamp (UTC), nonce (128-bit random),
    key_id, previous_hash, record_hash = SHA-256(canonical JSON of everything else), signature
    = Ed25519 over record_hash.

The writer also emits ``<log>.anchor.json``: the signed chain head (last sequence, head hash, record
count). Keeping a copy of the anchor elsewhere makes tail truncation detectable even if the attacker
also removes the final checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import uuid
from datetime import datetime, timezone
from typing import Callable

from kavach.provenance.keys import SigningKey

VERSION = 1
GENESIS = "GENESIS"


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_obj(obj) -> str:
    return sha256_bytes(canonical(obj))


def content_of(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if k not in ("record_hash", "signature")}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def seal(entry: dict, key: SigningKey) -> dict:
    entry["record_hash"] = sha256_obj(content_of(entry))
    entry["signature"] = key.sign(entry["record_hash"].encode())
    return entry


class ProvenanceWriter:
    """Append-only writer for one stream. Use as a context manager so the stream is always closed."""

    def __init__(self, log_path: str, key: SigningKey, model: dict, preprocessing: dict, inference_config: dict,
                 inputs_root: str | None = None, checkpoint_every: int = 50,
                 clock: Callable[[], datetime] = utc_now, nonce: Callable[[], str] = lambda: secrets.token_hex(16),
                 stream_id: str | None = None):
        self.path, self.key = log_path, key
        self.clock, self.nonce = clock, nonce
        self.stream_id = stream_id or uuid.uuid4().hex
        self.checkpoint_every = checkpoint_every
        self.seq, self.prev, self.n_records = 0, GENESIS, 0
        self.pre_sha, self.cfg_sha, self.model_sha = sha256_obj(preprocessing), sha256_obj(inference_config), model["sha256"]
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        self._f = open(log_path, "w", encoding="utf-8")
        self._closed = False
        self._emit({"type": "stream_start", "version": VERSION, "model": model, "preprocessing": preprocessing,
                    "preprocessing_sha256": self.pre_sha, "inference_config": inference_config,
                    "inference_config_sha256": self.cfg_sha,
                    "inputs_root": os.path.basename(os.path.normpath(inputs_root)) if inputs_root else None,
                    "checkpoint_every": checkpoint_every})

    def _emit(self, body: dict) -> dict:
        entry = {**body, "stream_id": self.stream_id, "sequence": self.seq,
                 "timestamp": self.clock().isoformat(), "nonce": self.nonce(), "key_id": self.key.key_id,
                 "previous_hash": self.prev}
        seal(entry, self.key)
        self._f.write(json.dumps(entry, sort_keys=True) + "\n")
        self._f.flush()
        self.prev, self.seq = entry["record_hash"], self.seq + 1
        return entry

    def record(self, input_file: str, input_sha256: str, output: dict, bbox=None) -> dict:
        e = self._emit({"type": "inference", "input": {"file": input_file, "sha256": input_sha256, "bbox": bbox},
                        "model_sha256": self.model_sha, "preprocessing_sha256": self.pre_sha,
                        "inference_config_sha256": self.cfg_sha, "output": output, "output_sha256": sha256_obj(output)})
        self.n_records += 1
        if self.checkpoint_every and self.n_records % self.checkpoint_every == 0:
            self.checkpoint(final=False)
        return e

    def checkpoint(self, final: bool) -> dict:
        return self._emit({"type": "checkpoint", "records": self.n_records, "head_hash": self.prev, "final": final})

    def close(self) -> dict:
        if self._closed:
            raise RuntimeError("stream already closed")
        cp = self.checkpoint(final=True)
        self._f.close()
        self._closed = True
        anchor = {"type": "anchor", "stream_id": self.stream_id, "last_sequence": cp["sequence"],
                  "head_hash": cp["record_hash"], "records": self.n_records, "key_id": self.key.key_id,
                  "timestamp": self.clock().isoformat()}
        anchor["signature"] = self.key.sign(canonical(anchor))
        with open(anchor_path(self.path), "w", encoding="utf-8") as f:
            json.dump(anchor, f, indent=1, sort_keys=True)
        return anchor

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not self._closed:
            self.close()


def anchor_path(log_path: str) -> str:
    return log_path[:-6] + ".anchor.json" if log_path.endswith(".jsonl") else log_path + ".anchor.json"
