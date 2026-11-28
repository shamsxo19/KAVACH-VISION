"""Ed25519 signing keys with stable key IDs.

* key ID = first 16 hex chars of SHA-256 over the raw 32-byte public key;
* the private key is stored as PKCS#8 PEM, encrypted when ``KAVACH_KEY_PASSPHRASE`` is set;
* verifiers are given *public* keys only (PEM files or a directory of them): a record signed by a key
  that is not in that trusted set is rejected.
"""
from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

DEFAULT_KEY_DIR = os.environ.get("KAVACH_KEY_DIR", os.path.expanduser("~/.kavach/provenance_keys"))
PRIVATE_NAME = "signing_key.pem"
PUBLIC_NAME = "signing_key.pub.pem"


def key_id_of(public_key: ed25519.Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return hashlib.sha256(raw).hexdigest()[:16]


def public_pem(public_key: ed25519.Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)


@dataclass
class SigningKey:
    private: ed25519.Ed25519PrivateKey

    @property
    def public(self) -> ed25519.Ed25519PublicKey:
        return self.private.public_key()

    @property
    def key_id(self) -> str:
        return key_id_of(self.public)

    def sign(self, message: bytes) -> str:
        return self.private.sign(message).hex()

    @classmethod
    def generate(cls) -> "SigningKey":
        return cls(ed25519.Ed25519PrivateKey.generate())

    @classmethod
    def from_seed(cls, seed: bytes) -> "SigningKey":
        """Deterministic key (lab / tests only)."""
        return cls(ed25519.Ed25519PrivateKey.from_private_bytes(hashlib.sha256(seed).digest()))

    def save(self, key_dir: str, passphrase: str | None = None) -> tuple[str, str]:
        os.makedirs(key_dir, exist_ok=True)
        passphrase = passphrase if passphrase is not None else os.environ.get("KAVACH_KEY_PASSPHRASE")
        enc = (serialization.BestAvailableEncryption(passphrase.encode()) if passphrase
               else serialization.NoEncryption())
        priv = os.path.join(key_dir, PRIVATE_NAME)
        pub = os.path.join(key_dir, PUBLIC_NAME)
        with open(priv, "wb") as f:
            f.write(self.private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc))
        try:
            os.chmod(priv, 0o600)
        except OSError:
            pass
        with open(pub, "wb") as f:
            f.write(public_pem(self.public))
        return priv, pub

    @classmethod
    def load(cls, key_dir: str, passphrase: str | None = None) -> "SigningKey":
        passphrase = passphrase if passphrase is not None else os.environ.get("KAVACH_KEY_PASSPHRASE")
        with open(os.path.join(key_dir, PRIVATE_NAME), "rb") as f:
            k = serialization.load_pem_private_key(f.read(), password=passphrase.encode() if passphrase else None)
        if not isinstance(k, ed25519.Ed25519PrivateKey):
            raise ValueError("signing key is not Ed25519")
        return cls(k)

    @classmethod
    def load_or_create(cls, key_dir: str = DEFAULT_KEY_DIR) -> "SigningKey":
        if os.path.exists(os.path.join(key_dir, PRIVATE_NAME)):
            return cls.load(key_dir)
        k = cls.generate()
        k.save(key_dir)
        return k


class TrustedKeys:
    """Public keys a verifier accepts, indexed by key ID."""

    def __init__(self, keys: dict[str, ed25519.Ed25519PublicKey] | None = None):
        self.keys = dict(keys or {})

    @classmethod
    def from_paths(cls, paths: list[str]) -> "TrustedKeys":
        keys = {}
        for p in paths:
            files = sorted(glob.glob(os.path.join(p, "*.pub.pem")) + glob.glob(os.path.join(p, "*.pub"))) \
                if os.path.isdir(p) else [p]
            for fp in files:
                with open(fp, "rb") as f:
                    k = serialization.load_pem_public_key(f.read())
                if isinstance(k, ed25519.Ed25519PublicKey):
                    keys[key_id_of(k)] = k
        return cls(keys)

    def add(self, public_key: ed25519.Ed25519PublicKey):
        self.keys[key_id_of(public_key)] = public_key

    def verify(self, key_id: str, message: bytes, signature_hex: str) -> bool | None:
        """True / False, or None when the key ID is not trusted."""
        k = self.keys.get(key_id)
        if k is None:
            return None
        try:
            k.verify(bytes.fromhex(signature_hex), message)
            return True
        except (InvalidSignature, ValueError):
            return False
