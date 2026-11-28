import os
import json
import hashlib
from cryptography.exceptions import InvalidSignature

class CryptoEngine:
    """Digests plus legacy sign/verify helpers. Keys live in :mod:`kavach.provenance.keys` (key IDs,
    optional passphrase encryption); the v1 unencrypted ``~/.kavach/keys`` store is no longer used."""

    @classmethod
    def _key(cls):
        from kavach.provenance.keys import DEFAULT_KEY_DIR, SigningKey
        return SigningKey.load_or_create(DEFAULT_KEY_DIR)

    @classmethod
    def get_public_key(cls):
        return cls._key().public

    @classmethod
    def get_public_key_fingerprint(cls):
        return cls._key().key_id

    @staticmethod
    def compute_digest(file_path):
        """Compute strict SHA-256 digest of a file. Returns error if not found."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Cannot compute digest: {file_path} not found.")
            
        hasher = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
        
    @staticmethod
    def hash_string(data_str: str) -> str:
        return hashlib.sha256(data_str.encode('utf-8')).hexdigest()

    @classmethod
    def sign_record(cls, data: dict) -> str:
        """Ed25519 over the canonical JSON of ``data``."""
        canonical_data = json.dumps(data, sort_keys=True, separators=(',', ':'))
        return cls._key().sign(canonical_data.encode('utf-8'))

    @classmethod
    def verify_signature(cls, data: dict, signature_hex: str) -> bool:
        canonical_data = json.dumps(data, sort_keys=True, separators=(',', ':'))
        try:
            cls.get_public_key().verify(bytes.fromhex(signature_hex), canonical_data.encode('utf-8'))
            return True
        except (InvalidSignature, ValueError):
            return False
