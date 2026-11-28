"""Unified model loading for TorchScript, ONNX and PyTorch state_dict files.

A ``ModelHandle`` hides the serialisation format and states, per capability,
what the assessor can actually do with the model:

=================  ========  ===========  =========  ===========
format             execute   gradients    weights    access
=================  ========  ===========  =========  ===========
TorchScript        yes       yes          yes        white_box
state_dict + arch  yes       yes          yes        white_box
state_dict only    no        no           yes        grey_box
ONNX               yes       no           yes [1]_   black_box
anything + force   yes       no           no         black_box
=================  ========  ===========  =========  ===========

.. [1] ONNX initializers are readable, so parameter statistics run at
   grey-box level; behavioural checks are query-only.

``force_black_box=True`` hides everything except input -> output queries, to
demonstrate (and test) the graceful fallback of white-box methods.
"""
from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, field

import numpy as np

from kavach.crypto.engine import CryptoEngine
from kavach.models.preprocess import normalise_config
from kavach.schema import AccessLevel

# Architectures that can be rebuilt from a bare state_dict. Users can register their own.
_ARCH_REGISTRY: dict[str, type] = {}


def register_architecture(name: str, cls: type):
    _ARCH_REGISTRY[name] = cls


def _ensure_builtin_archs():
    if not _ARCH_REGISTRY:
        from kavach.lab.models import ARCHITECTURES
        for k, v in ARCHITECTURES.items():
            _ARCH_REGISTRY.setdefault(k, v)


SUFFIXES = (".torchscript.pt", ".pth", ".pt", ".onnx")


def model_stem(path: str) -> str:
    base = os.path.basename(path)
    for s in SUFFIXES:
        if base.endswith(s):
            return base[: -len(s)]
    return os.path.splitext(base)[0]


def find_card(path: str) -> str | None:
    """Locate the ``<name>.model.json`` sidecar describing classes and preprocessing."""
    d = os.path.dirname(os.path.abspath(path))
    cand = os.path.join(d, model_stem(path) + ".model.json")
    if os.path.exists(cand):
        return cand
    base = os.path.basename(path)
    for f in sorted(os.listdir(d)):
        if f.endswith(".model.json"):
            try:
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    if base in json.load(fh).get("files", {}).values():
                        return os.path.join(d, f)
            except (OSError, ValueError):
                continue
    return None


def detect_format(path: str) -> str:
    if path.endswith(".onnx"):
        return "onnx"
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        if any("/code/" in n or n.startswith("code/") for n in names):
            return "torchscript"
        return "pytorch_state_dict"
    raise ValueError(f"{path}: unrecognised model format (expected .onnx, TorchScript or a state_dict)")


@dataclass
class ModelHandle:
    path: str
    format: str
    digest: str
    classes: list[str]
    preprocessing: dict
    card: dict = field(default_factory=dict)
    card_path: str | None = None
    architecture: str | None = None
    forced_black_box: bool = False
    notes: list[str] = field(default_factory=list)
    _torch_module: object = None
    _ort_session: object = None
    _state_dict: dict | None = None
    _onnx_weights: dict | None = None

    # ---- capability report ------------------------------------------------
    @property
    def can_execute(self) -> bool:
        return self._torch_module is not None or self._ort_session is not None

    @property
    def has_gradients(self) -> bool:
        return self._torch_module is not None and not self.forced_black_box

    @property
    def has_weights(self) -> bool:
        return (self._state_dict is not None or self._onnx_weights is not None) and not self.forced_black_box

    @property
    def access_level(self) -> AccessLevel:
        if self.has_gradients:
            return AccessLevel.WHITE_BOX
        if self.can_execute:
            return AccessLevel.BLACK_BOX
        if self.has_weights:
            return AccessLevel.GREY_BOX
        return AccessLevel.NONE

    @property
    def weights_access_level(self) -> AccessLevel:
        if not self.has_weights:
            return AccessLevel.NONE
        return AccessLevel.WHITE_BOX if self.has_gradients else AccessLevel.GREY_BOX

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def describe(self) -> dict:
        return {
            "file": os.path.basename(self.path), "format": self.format, "sha256": self.digest,
            "architecture": self.architecture, "classes": self.classes, "access_level": self.access_level.value,
            "can_execute": self.can_execute, "gradients": self.has_gradients, "weights_readable": self.has_weights,
            "forced_black_box": self.forced_black_box, "card": os.path.basename(self.card_path) if self.card_path else None,
            "notes": self.notes,
        }

    # ---- execution --------------------------------------------------------
    def logits(self, X: np.ndarray, batch: int = 512) -> np.ndarray:
        """Query the model: normalised NCHW float32 -> logits [N, num_classes]."""
        if not self.can_execute:
            raise RuntimeError(f"{os.path.basename(self.path)} cannot be executed (access={self.access_level.value})")
        X = np.ascontiguousarray(X, dtype=np.float32)
        outs = []
        if self._torch_module is not None:
            import torch
            with torch.no_grad():
                for i in range(0, len(X), batch):
                    outs.append(self._torch_module(torch.from_numpy(X[i:i + batch])).numpy())
        else:
            name = self._ort_session.get_inputs()[0].name
            for i in range(0, len(X), batch):
                outs.append(self._ort_session.run(None, {name: X[i:i + batch]})[0])
        return np.concatenate(outs).astype(np.float64)

    def probs(self, X: np.ndarray) -> np.ndarray:
        z = self.logits(X)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.logits(X).argmax(1)

    def torch_module(self):
        """Differentiable module (white-box only)."""
        if not self.has_gradients:
            raise RuntimeError(f"gradients unavailable at access level {self.access_level.value}")
        return self._torch_module

    def parameters(self) -> dict[str, np.ndarray]:
        """Named parameter tensors (white-/grey-box only)."""
        if not self.has_weights:
            raise RuntimeError(f"weights unavailable at access level {self.access_level.value}")
        if self._state_dict is not None:
            return {k: v.detach().cpu().numpy() for k, v in self._state_dict.items() if hasattr(v, "detach")}
        return dict(self._onnx_weights)


def load_model(path: str, preprocessing: dict | None = None, classes: list[str] | None = None,
               architecture: str | None = None, force_black_box: bool = False) -> ModelHandle:
    """Load any supported model file. Missing metadata is reported in ``notes``, never invented."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    fmt = detect_format(path)
    card_path = find_card(path)
    card = {}
    if card_path:
        with open(card_path, encoding="utf-8") as f:
            card = json.load(f)
    notes = []
    classes = classes or card.get("classes")
    pre = preprocessing or card.get("preprocessing")
    if pre is None:
        notes.append("no preprocessing config found; using framework defaults")
    arch = architecture or card.get("architecture")
    h = ModelHandle(path=path, format=fmt, digest=CryptoEngine.compute_digest(path), classes=list(classes or []),
                    preprocessing=normalise_config(pre), card=card, card_path=card_path, architecture=arch,
                    forced_black_box=force_black_box, notes=notes)

    if fmt == "torchscript":
        import torch
        m = torch.jit.load(path, map_location="cpu")
        m.eval()
        h._torch_module = m
        h._state_dict = dict(m.state_dict())
    elif fmt == "pytorch_state_dict":
        import torch
        sd = torch.load(path, map_location="cpu", weights_only=True)  # never unpickle arbitrary objects
        if not isinstance(sd, dict):
            raise ValueError(f"{path}: expected a state_dict")
        h._state_dict = sd
        _ensure_builtin_archs()
        if arch and arch in _ARCH_REGISTRY:
            n = len(classes) if classes else _infer_num_classes(sd)
            m = _ARCH_REGISTRY[arch](n)
            m.load_state_dict(sd)
            m.eval()
            h._torch_module = m
        else:
            notes.append(f"architecture {arch!r} is not registered: weights readable but model not executable"
                         if arch else "no architecture declared: weights readable but model not executable")
    else:
        import onnx
        import onnxruntime as ort
        from onnx import numpy_helper
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
        h._ort_session = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        g = onnx.load(path).graph
        h._onnx_weights = {t.name: numpy_helper.to_array(t) for t in g.initializer}

    if not h.classes and h.can_execute:
        n = h.logits(np.zeros((1, 3, *h.preprocessing["input_size"]), np.float32)).shape[1]
        h.classes = [str(i) for i in range(n)]
        notes.append("class names unknown; using output indices")
    if force_black_box:
        h.notes.append("black-box mode forced: only input->output queries are used")
    return h


def _infer_num_classes(sd: dict) -> int:
    last = [v for k, v in sd.items() if k.endswith("weight") and getattr(v, "ndim", 0) == 2]
    return int(last[-1].shape[0]) if last else 0
