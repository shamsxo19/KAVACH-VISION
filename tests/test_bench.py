"""KAVACH-Bench tests: attacks, detectors and an end-to-end run on offline synthetic data."""
import json

import numpy as np
import pytest

from kavach.bench import detect
from kavach.bench.attacks import Attack, poison, triggered_test_set
from kavach.bench.data import synthetic, trusted_split
from kavach.bench.run import BenchConfig, results_table, run_one, tpr_at_fpr


@pytest.fixture(scope="module")
def data():
    return synthetic(n_train=1500, n_test=300)


def test_attacks_change_images_as_specified(data):
    x = data.x_train[:50]
    b = Attack("badnets").apply(x)
    diff = (b != x).any(-1)
    assert diff[:, -4:-1, -4:-1].any() and not diff[:, :-4, :].any()        # only the bottom-right patch
    bl = Attack("blend").apply(x).astype(int) - x
    assert (bl != 0).mean() > 0.5 and np.abs(bl).max() <= 0.2 * 255 + 1      # everywhere, but faint
    w = Attack("wanet").apply(x).astype(int) - x
    assert 0 < np.abs(w).mean() < 20                                         # invisible-ish warp
    s = Attack("sig").apply(x).astype(int) - x
    assert np.abs(s).max() <= 21
    assert np.array_equal(Attack("wanet", seed=3).apply(x), Attack("wanet", seed=3).apply(x))


def test_poison_dirty_vs_clean_label(data):
    x, y = data.x_train, data.y_train
    xp, yp, idx = poison(x, y, Attack("badnets", target=0, rate=0.1))
    assert len(idx) == round(0.1 * len(y)) and (yp[idx] == 0).all() and (y[idx] != 0).all()
    xs, ys, sidx = poison(x, y, Attack("sig", target=0, rate=0.5))
    assert (ys == y).all() and (y[sidx] == 0).all()                           # clean-label: labels untouched
    assert len(triggered_test_set(data.x_test, data.y_test, Attack("badnets"))) == (data.y_test != 0).sum()


def test_trusted_split_is_stratified(data):
    t, rest = trusted_split(data.y_train, 0.1)
    assert len(np.intersect1d(t, rest)) == 0 and len(t) + len(rest) == len(data.y_train)
    assert set(np.unique(data.y_train[t])) == set(np.unique(data.y_train))


def test_metric_and_baselines_on_planted_structure():
    labels = np.r_[np.zeros(95), np.ones(5)].astype(int)
    assert tpr_at_fpr(labels, np.r_[np.zeros(95), np.ones(5)], 0.05) == 1.0
    rng = np.random.default_rng(0)
    feats = rng.normal(0, 1, (400, 16))
    feats[:30] += 6 * np.eye(16)[0]                                          # poisoned direction in class 0
    y = np.r_[np.zeros(200), np.ones(200)].astype(int)
    truth = np.zeros(400, int)
    truth[:30] = 1
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(truth, detect.spectral_signatures(feats, y)) > 0.95
    assert roc_auc_score(truth, detect.activation_clustering(feats, y)) > 0.95
    # poison is ~half of the target class (the CIFAR-10 protocol): AC must still score that class
    half = rng.normal(0, 1, (400, 16))
    half[:90] += 6 * np.eye(16)[0]
    yh = np.r_[np.zeros(200), np.ones(200)].astype(int)
    ac = detect.activation_clustering(half, yh)
    assert np.ptp(ac[:200]) > 0.1 and ac[:200].max() > ac[200:].max()


def test_end_to_end_run(data, tmp_path):
    cfg = BenchConfig(dataset="synthetic", attack="badnets", arch="smallcnn", epochs=4, out_dir=str(tmp_path),
                      strip_n=2)
    r = run_one(cfg, log=lambda *a: None, data=data)
    saved = json.load(open(r["path"]))
    assert set(saved["detectors"]) == {"kavach", "kavach_template", "spectral_signatures", "activation_clustering",
                                       "strip"}
    assert saved["detectors"]["kavach_template"]["auroc"] > 0.9
    assert saved["sizes"]["poisoned"] > 0 and saved["victim"]["clean_accuracy"] > 0.5
    assert saved["detectors"]["kavach"]["auroc"] > 0.9          # a visible patch on toy data must be found
    assert saved["detectors"]["kavach"]["hotspots"]              # ... and localised by the hotspot miner
    table = results_table([r["path"]])
    assert "| synthetic | badnets |" in table


def test_channel_mask_prunes_last_layer():
    import torch
    from kavach.bench.models import build
    from kavach.bench.repair import ChannelMask, channel_activations
    m = build("smallcnn", 3).eval()
    x = np.random.default_rng(0).integers(0, 255, (8, 32, 32, 3), dtype=np.uint8)
    act = channel_activations(m, x, "synthetic")
    assert act.shape == (128,) and (act >= 0).all()
    cm = ChannelMask(m)
    cm.mask = torch.zeros(128)
    cm.mask[:5] = 1
    from kavach.bench.train import to_tensor
    f = m.features(to_tensor(x, "synthetic", "cpu"))
    assert (f[:, 5:] == 0).all()
    cm.remove()
    assert (m.features(to_tensor(x, "synthetic", "cpu"))[:, 5:] != 0).any()


def test_repair_end_to_end(data, tmp_path):
    from kavach.bench.repair import repair_table, run_repair
    cfg = BenchConfig(dataset="synthetic", attack="badnets", arch="smallcnn", epochs=8, out_dir=str(tmp_path))
    # only 30 calibration images on the toy set: the p-value floor is 2/31, so use a looser threshold
    r = run_repair(cfg, log=lambda *a: None, data=data, remove_p=0.1, oracle=True, ft_epochs=2)
    saved = json.load(open(r["path"]))["results"]
    assert set(saved) == {"victim", "kavach_filter_retrain", "kavach_filter_retrain_fp", "kavach_targeted_retrain",
                          "kavach_targeted_retrain_fp", "kavach_template_retrain", "kavach_template_retrain_fp",
                          "fine_pruning", "oracle_retrain"}
    assert saved["kavach_template_retrain"]["poison_removed"] >= saved["kavach_filter_retrain"]["poison_removed"]
    tg = saved["kavach_targeted_retrain"]
    # 4 toy classes and a loose threshold make the flag enrichment marginal, so the pass may abstain;
    # target inference itself is covered by test_infer_target_from_flag_concentration
    assert tg["inferred_target"] in (0, None) and tg["poison_removed"] >= saved["kavach_filter_retrain"]["poison_removed"]
    assert tg["attack_success_rate"] < 0.2
    k = saved["kavach_filter_retrain"]
    assert k["poison_removed"] / k["poison_total"] > 0.9 and k["clean_removed_frac"] < 0.15
    v = saved["victim"]["attack_success_rate"]
    assert v > 0.5 and k["attack_success_rate"] < v - 0.3          # the filter removes the backdoor
    assert k["clean_accuracy"] > saved["victim"]["clean_accuracy"] - 0.1
    assert "| synthetic | badnets |" in repair_table([r["path"]])


def test_summary_over_seeds(tmp_path):
    from kavach.bench.repair import METHODS
    from kavach.bench.run import DETECTORS, write_json
    from kavach.bench.summary import summary
    asr = {("badnets", 0): 0.1, ("badnets", 1): 0.3, ("blend", 0): 0.5, ("blend", 1): 0.9, ("badnets", 2): 0.9}
    for (a, s), v in asr.items():                              # seed 2 has no blend result
        cfg = {"dataset": "synthetic", "attack": a, "seed": s}
        res = {m: {"clean_accuracy": 0.9, "attack_success_rate": v} for m in METHODS
               if not (m == "oracle_retrain" and s == 0)}
        res["kavach_targeted_retrain"]["inferred_target_correct"] = s != 1 or None
        write_json(str(tmp_path / f"repair_{a}_s{s}.json"), {"config": cfg, "results": res})
        write_json(str(tmp_path / f"{a}_s{s}.json"),
                   {"config": cfg, "detectors": {d: {"auroc": v} for d in DETECTORS}})
    text = summary(str(tmp_path))
    assert "| synthetic | blend | 2 | 0.700 ± 0.283 |" in text          # sample std over seeds
    # overall: per-seed means 0.3 and 0.6; the incomplete seed 2 is left out
    assert "| **mean** | all | 2 | 0.450 ± 0.212 |" in text
    assert "| fine-pruning (FP) | 2 | +0.000 ± 0.000 | 0.450 ± 0.212 |" in text
    assert "| oracle | 1 | +0.000 | 0.600 |" in text                    # seed 0 has no oracle
    assert "correct 3, wrong 0, abstained 2 (of 5 runs)" in text
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("attack,rate", [("blend", 0.1), ("sig", 0.5)])
def test_template_recovers_additive_trigger(data, attack, rate):
    """The first pass found only some of the poison; the estimated trigger finds the rest."""
    from kavach.bench.detect import template_scores
    x, y = data.x_train, data.y_train
    t, c = trusted_split(y, 0.2)
    cal, fit = t[::2], t[1::2]
    xp, yp, idx = poison(x[c], y[c], Attack(attack, target=0, rate=rate))
    flagged = np.zeros(len(yp), bool)
    flagged[idx[::3]] = True                                  # a third of the poison was flagged
    flagged[np.where(yp != 0)[0][::40]] = True                # plus some clean flags elsewhere
    tm = template_scores(xp, yp, flagged, 4, x[fit], x[cal], y[cal])
    assert tm["applied"] and tm["target"] == 0
    missed = np.setdiff1d(idx, idx[::3])
    assert (tm["p_value"][missed] < 0.05).mean() > 0.9
    clean_t = np.setdiff1d(np.where(yp == 0)[0], idx)
    assert (tm["p_value"][clean_t] < 0.05).mean() < 0.2
    assert (tm["p_value"][yp != 0] == 1).all()                # only the target class is scored


def test_template_abstains_without_shared_trigger(data):
    from kavach.bench.detect import template_scores
    x, y = data.x_train, data.y_train
    t, c = trusted_split(y, 0.2)
    cal, fit = t[::2], t[1::2]
    xc, yc = x[c], y[c]
    flagged = np.zeros(len(yc), bool)
    flagged[np.where(yc == 1)[0][::3]] = True                 # flags concentrate in class 1, no trigger
    tm = template_scores(xc, yc, flagged, 4, x[fit], x[cal], y[cal])
    assert tm["target"] == 1 and not tm["applied"] and (tm["p_value"] == 1).all()


def test_infer_target_from_flag_concentration():
    from kavach.bench.repair import infer_target
    y = np.repeat(np.arange(5), 200)
    flagged = np.zeros(1000, bool)
    flagged[::50] = True                       # 2% background flags in every class
    assert infer_target(flagged, y, 5)[0] is None
    flagged[200:300] = True                    # class 1 is heavily flagged
    assert infer_target(flagged, y, 5)[0] == 1

def test_target_class_names_runs_apart():
    assert BenchConfig(seed=1).sid == "_s1" and BenchConfig(seed=1, target=3).sid == "_s1_t3"
