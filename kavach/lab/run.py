"""``kavach lab assess``: run the whole framework on the lab and score it against the ground truth."""
from __future__ import annotations

import glob
import json
import os

from kavach.governance.assess import AssessConfig
from kavach.governance.run import write_run
from kavach.lab.scorecard import load_truth, score_report
from kavach.provenance.keys import SigningKey


def lab_config(lab_dir: str, out_dir: str, black_box: bool = False, nc_steps: int = 200) -> AssessConfig:
    ext = ".onnx" if black_box else ".torchscript.pt"
    m = lambda n: os.path.join(lab_dir, "models", n + ext)  # noqa: E731
    with open(os.path.join(lab_dir, "provenance", "manifest.json"), encoding="utf-8") as f:
        inputs = json.load(f)["inputs"]           # where each log's inputs live (deployment metadata)
    logs = [(lg, os.path.join(lab_dir, inputs.get(os.path.basename(lg)[:-6], "field/baseline")))
            for lg in sorted(glob.glob(os.path.join(lab_dir, "provenance", "logs", "*.jsonl")))]
    return AssessConfig(
        out_dir=out_dir, dataset=os.path.join(lab_dir, "contributed"), reference=os.path.join(lab_dir, "reference"),
        approved_model=m("approved"), models=[m("approved"), m("vendor_backdoored"), m("vendor_substituted")],
        black_box=black_box,
        field_batches=sorted(glob.glob(os.path.join(lab_dir, "field", "*"))),
        logs=logs, trusted_keys=[os.path.join(lab_dir, "provenance", "keys")], reexecute=True, nc_steps=nc_steps,
        # every lab scenario log is a deliberate variant of the same clean stream, so a shared nonce registry
        # would (correctly) call them all cross-log replays; the lab scores each scenario on its own instead
        cross_log_replay=False)


def lab_assess(lab_dir: str, out_dir: str, black_box: bool = False, key: SigningKey | None = None, log=None) -> dict:
    truth = load_truth(lab_dir)
    cfg = lab_config(lab_dir, out_dir, black_box)
    return write_run(cfg, key=key, scorecard_fn=lambda rep: score_report(rep, truth), log=log)
