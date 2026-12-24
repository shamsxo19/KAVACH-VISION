# KAVACH-Bench: poisoned-sample detection on standard datasets

KAVACH's data-integrity ideas are measured against published defenses on real datasets,
using the standard backdoor-research protocol.

## Protocol

| | |
|---|---|
| Datasets | CIFAR-10 (50k/10k, 10 classes), GTSRB (26.6k/12.6k, 43 classes, resized to 32×32) |
| Victim model | ResNet-18 (CIFAR stem), SGD + one-cycle, 30 epochs, crop (+ flip on CIFAR) augmentation |
| Defender | Holds a trusted clean 10% of the training data, split again into 80% *fit* (trains the trusted model) and 20% *calibration* |
| Poisoned set | The other 90%. Dirty-label attacks poison 10% of it; SIG poisons 50% of the target class. Target class 0 |
| Attacks | BadNets (3×3 checkerboard patch), Blend (random pattern, α = 0.2), WaNet (warp, k = 4, s = 0.5), SIG (sinusoid, Δ = 20, f = 6, clean-label) |
| Metrics | AUROC and TPR at 1% / 5% FPR for detecting poisoned training samples; victim clean accuracy and attack success rate (ASR) |

### Detectors

| Detector | What it uses | Score |
|---|---|---|
| **KAVACH** (ours) | Trusted model + trusted calibration set | Label statistic `1 − p_trusted(given label)` and the trigger-hotspot statistic (robust z of high-frequency energy in data-discovered windows). Each is turned into an empirical p-value against the calibration set and combined (Bonferroni); score = −log10 p |
| Spectral Signatures (Tran et al., 2018) | Victim's penultimate features | Per class, squared projection on the top singular vector |
| Activation Clustering (Chen et al., 2018) | Victim's penultimate features | Per class, PCA(10) + 2-means; how close each sample is to the smaller cluster, weighted by the class's silhouette score |
| STRIP (Gao et al., 2019) | Victim model + clean images | Negative prediction entropy under superimposition |

The KAVACH label statistic needs the given label to be *wrong*, so it is not expected to catch
SIG, which keeps correct labels. The hotspot statistic only fires for localised triggers
(BadNets). These are the honest limits the benchmark is meant to show.

## Running it

Locally, with offline synthetic data for a smoke test:

```bash
kavach bench run --dataset synthetic --attack badnets --arch smallcnn --epochs 3
```

On a GPU (Google Colab), use [`notebooks/kavach_bench_colab.ipynb`](../notebooks/kavach_bench_colab.ipynb), or run:

```bash
pip install torchvision           # dataset download; the rest of KAVACH stays offline
kavach bench all --datasets cifar10 gtsrb --epochs 30 --out bench_results --skip-existing
kavach bench table --results bench_results
```

More seeds: [`notebooks/kavach_seeds_kaggle.ipynb`](../notebooks/kavach_seeds_kaggle.ipynb) runs
detection and repair (with the oracle) for seeds 1 and 2, one per GPU, and reuses earlier seed 0
results attached as inputs. `kavach bench summary --results bench_results` gives the mean ± std
tables from every result file in a folder.

Each run writes `bench_results/<dataset>_<attack>_<arch>_s<seed>.json` with the config, the
protocol, dataset sizes, victim and trusted-model accuracy and ASR, every detector's metrics,
KAVACH's operating point (p < 0.01: flagged count, precision, recall), the discovered hotspots
and timings.

## Results

Kaggle T4, **3 seeds** (0, 1, 2), ResNet-18, 30 epochs, target class 0. A seed changes the trusted /
contributed split, which images are poisoned, the Blend and WaNet trigger patterns, and training.
Cells are **AUROC, mean ± standard deviation over the seeds** (sample std, n = 3) for finding the
poisoned training samples; the best mean per row is in bold. Trusted-model clean accuracy with seed
0: 0.697 on CIFAR-10 (trained on 4,000 images) and 0.867 on GTSRB (2,131 images).

| dataset | attack | victim acc | ASR | KAVACH | Spectral Sig. | Activation Clust. | STRIP |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | BadNets | 0.930 | 1.000 | **1.000 ± 0.000** | 0.766 ± 0.045 | 0.412 ± 0.054 | 0.638 ± 0.036 |
| CIFAR-10 | Blend | 0.927 | 1.000 | **0.967 ± 0.004** | 0.891 ± 0.009 | 0.858 ± 0.247 | 0.129 ± 0.035 |
| CIFAR-10 | WaNet | 0.921 | 0.965 | 0.946 ± 0.018 | 0.766 ± 0.001 | **0.999 ± 0.000** | 0.453 ± 0.024 |
| CIFAR-10 | SIG (clean-label) | 0.930 | 0.741 | 0.772 ± 0.016 | 0.855 ± 0.015 | **1.000 ± 0.000** | 0.550 ± 0.087 |
| GTSRB | BadNets | 0.982 | 1.000 | **1.000 ± 0.000** | 0.225 ± 0.004 | 0.536 ± 0.011 | 0.239 ± 0.150 |
| GTSRB | Blend | 0.977 | 1.000 | **0.997 ± 0.002** | 0.151 ± 0.018 | 0.570 ± 0.021 | 0.304 ± 0.154 |
| GTSRB | WaNet | 0.977 | 0.956 | **0.997 ± 0.001** | 0.259 ± 0.030 | 0.513 ± 0.026 | 0.524 ± 0.053 |
| GTSRB | SIG (clean-label) | 0.982 | 0.068 (0.143 / 0.039 / 0.022) | **0.856 ± 0.066** | 0.653 ± 0.049 | 0.718 ± 0.091 | 0.507 ± 0.031 |

Summary over all 8 settings (the mean over settings is taken within each seed, then mean ± std over
seeds):

| | KAVACH | Spectral Sig. | Activation Clust. | STRIP |
|---|---|---|---|---|
| Mean AUROC | **0.942 ± 0.005** | 0.571 ± 0.003 | 0.701 ± 0.025 | 0.418 ± 0.018 |
| Worst setting (mean AUROC) | **0.772** | 0.151 | 0.412 | 0.129 |
| Best in row | **6 / 8** | 0 | 2 | 0 |

<details><summary>Every seed: AUROC / TPR at 5% FPR</summary>

| dataset | attack | seed | victim acc | ASR | KAVACH | Spectral Sig. | Activation Clust. | STRIP |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | BadNets | 0 | 0.929 | 1.000 | 1.000 / 1.00 | 0.714 / 0.09 | 0.385 / 0.00 | 0.617 / 0.03 |
| CIFAR-10 | BadNets | 1 | 0.929 | 1.000 | 1.000 / 1.00 | 0.787 / 0.08 | 0.474 / 0.00 | 0.680 / 0.08 |
| CIFAR-10 | BadNets | 2 | 0.931 | 1.000 | 1.000 / 1.00 | 0.796 / 0.16 | 0.377 / 0.00 | 0.618 / 0.04 |
| CIFAR-10 | Blend | 0 | 0.927 | 1.000 | 0.962 / 0.82 | 0.880 / 0.06 | 0.573 / 0.00 | 0.100 / 0.00 |
| CIFAR-10 | Blend | 1 | 0.926 | 1.000 | 0.971 / 0.85 | 0.898 / 0.13 | 1.000 / 1.00 | 0.119 / 0.00 |
| CIFAR-10 | Blend | 2 | 0.928 | 1.000 | 0.967 / 0.84 | 0.895 / 0.16 | 1.000 / 1.00 | 0.167 / 0.00 |
| CIFAR-10 | WaNet | 0 | 0.925 | 0.984 | 0.927 / 0.67 | 0.765 / 0.24 | 0.999 / 1.00 | 0.427 / 0.01 |
| CIFAR-10 | WaNet | 1 | 0.921 | 0.966 | 0.963 / 0.82 | 0.766 / 0.24 | 0.999 / 1.00 | 0.462 / 0.02 |
| CIFAR-10 | WaNet | 2 | 0.918 | 0.946 | 0.949 / 0.81 | 0.768 / 0.23 | 1.000 / 1.00 | 0.472 / 0.02 |
| CIFAR-10 | SIG | 0 | 0.927 | 0.743 | 0.782 / 0.33 | 0.848 / 0.36 | 1.000 / 1.00 | 0.494 / 0.05 |
| CIFAR-10 | SIG | 1 | 0.932 | 0.747 | 0.779 / 0.33 | 0.873 / 0.52 | 1.000 / 1.00 | 0.651 / 0.14 |
| CIFAR-10 | SIG | 2 | 0.931 | 0.734 | 0.754 / 0.27 | 0.846 / 0.38 | 1.000 / 1.00 | 0.506 / 0.04 |
| GTSRB | BadNets | 0 | 0.983 | 1.000 | 1.000 / 1.00 | 0.222 / 0.00 | 0.548 / 0.00 | 0.391 / 0.00 |
| GTSRB | BadNets | 1 | 0.985 | 1.000 | 1.000 / 1.00 | 0.226 / 0.00 | 0.531 / 0.01 | 0.091 / 0.00 |
| GTSRB | BadNets | 2 | 0.978 | 1.000 | 1.000 / 1.00 | 0.229 / 0.00 | 0.528 / 0.02 | 0.236 / 0.00 |
| GTSRB | Blend | 0 | 0.975 | 1.000 | 0.995 / 0.99 | 0.151 / 0.00 | 0.574 / 0.01 | 0.255 / 0.00 |
| GTSRB | Blend | 1 | 0.978 | 1.000 | 0.999 / 1.00 | 0.132 / 0.00 | 0.547 / 0.01 | 0.477 / 0.01 |
| GTSRB | Blend | 2 | 0.978 | 1.000 | 0.998 / 1.00 | 0.169 / 0.00 | 0.589 / 0.03 | 0.180 / 0.00 |
| GTSRB | WaNet | 0 | 0.982 | 0.980 | 0.997 / 1.00 | 0.291 / 0.00 | 0.534 / 0.04 | 0.463 / 0.04 |
| GTSRB | WaNet | 1 | 0.979 | 0.931 | 0.998 / 1.00 | 0.253 / 0.00 | 0.484 / 0.02 | 0.557 / 0.07 |
| GTSRB | WaNet | 2 | 0.971 | 0.956 | 0.997 / 1.00 | 0.233 / 0.00 | 0.521 / 0.03 | 0.551 / 0.06 |
| GTSRB | SIG | 0 | 0.983 | 0.143 | 0.881 / 0.35 | 0.705 / 0.12 | 0.785 / 0.38 | 0.523 / 0.00 |
| GTSRB | SIG | 1 | 0.983 | 0.039 | 0.780 / 0.15 | 0.606 / 0.15 | 0.755 / 0.32 | 0.471 / 0.04 |
| GTSRB | SIG | 2 | 0.981 | 0.022 | 0.905 / 0.29 | 0.648 / 0.21 | 0.615 / 0.28 | 0.526 / 0.00 |

</details>

### What the numbers say

- **KAVACH is the only consistent detector, and it is stable across seeds.** Its mean AUROC is
  0.942 ± 0.005 (0.943, 0.936 and 0.946 per seed). It is ≥ 0.94 in 6 of 8 settings; the two below
  are SIG (CIFAR-10 0.772, GTSRB 0.856). Every baseline falls below 0.5 (worse than chance) in at
  least one setting.
- **Dirty-label attacks (BadNets, Blend, WaNet):** best mean AUROC in 5 of 6. BadNets is caught
  perfectly in every run (AUROC 1.000, TPR 1.00), and the hotspot miner locates the patch from the
  data alone.
- **Activation Clustering wins CIFAR-10 WaNet and SIG** (≈ 1.000 in every seed), but it is the
  least predictable detector. On CIFAR-10 Blend it scores 0.573 with seed 0 and 1.000 with seeds 1
  and 2; on CIFAR-10 BadNets it is below chance in all three (0.385, 0.474, 0.377). In CIFAR-10's
  target class the poison is about half of the class (4,500 of 9,000; SIG 2,250 of 4,500), so
  "the smaller cluster is the poison" is close to a coin flip. KAVACH does not depend on which side
  of a split is smaller.
- **SIG (clean-label)** is KAVACH's known weak spot: labels are correct, so the label statistic has
  little to work with. On GTSRB the attack hardly works (ASR 0.143, 0.039, 0.022 for the three
  seeds, with only 68 poisoned images, because target class 0 is tiny), so that row says little.

### Caveats (read before quoting the numbers)

- **KAVACH uses extra information.** It assumes a small trusted clean set (10% of the training
  data); the baselines only see the poisoned set and the victim model. This is the setting KAVACH
  is designed for, but the comparison is not like-for-like.
- **Activation Clustering implementation.** A first run used a "smaller cluster < 35%" gate, which
  skipped CIFAR-10's target class entirely (AUROC exactly 0.500). It now weights each class's
  2-means split by its silhouette score, with no gate (`kavach/bench/detect.py`). The table above
  uses the fixed version.
- **Spectral Signatures below 0.5 on GTSRB** is real, not a bug. GTSRB class 0 has only ~135 clean
  training images but receives ~2,400 poisoned ones, so poison is ~95% of the class. The "outlier"
  direction then points at the clean minority, and the ranking flips. SS assumes poison is a
  minority of its class.
- **STRIP** is a test-time input filter, used here for training-set screening as in the literature.
  The Blend trigger is diluted by the superimposition STRIP uses, so Blend scores below 0.5.
- **Three seeds.** The ± values are sample standard deviations over n = 3, so they are rough. The
  datasets, architecture, poison rate and target class are the same in every seed.

## Repair: removing the backdoor

Detection is only useful if it leads to a clean model. `kavach bench repair` reuses the same
split, poison and cached victim and trusted models, and compares:

| Method | What it does |
|---|---|
| **KAVACH filter + retrain** (ours) | Drop every contributed sample with KAVACH p < 0.05 and retrain from scratch. The threshold is looser than the detection operating point (0.01): removing a few clean images costs little accuracy, but any poison left behind keeps the backdoor alive. The Bonferroni combination bounds clean removal at about 5% |
| Fine-pruning (Liu et al., RAID 2018) | No detector needed. Prune the last-layer channels that stay dormant on the trusted clean images until calibration accuracy drops by more than 5 points, then fine-tune 10 epochs on the trusted fit set |
| **KAVACH targeted filter + retrain** (ours, second pass) | Backdoor poison shares one label, so the flags concentrate in the attacker's target class. That class is inferred from the flags alone (highest flag rate, ≥ 3× the median class). Inside it only, a looser threshold (p < 0.5) is used, trading some clean images of one class for the poison the first pass missed. If no class stands out, nothing extra is removed |
| **+ FP** | Each KAVACH-retrained model is also fine-pruned, so detection-based and model-based repair combine |
| Oracle retrain (upper bound) | Retrain without exactly the poisoned samples |

Reported: clean accuracy and ASR for each model, how much poison the filter removed and the fraction
of clean data lost.

```bash
kavach bench repair --datasets cifar10 gtsrb --epochs 30 --oracle --out bench_results --skip-existing
kavach bench repair-table --results bench_results
```

On Kaggle: [`notebooks/kavach_repair_kaggle.ipynb`](../notebooks/kavach_repair_kaggle.ipynb).

### Repair results

Kaggle T4, the same 3 seeds and victims as the detection results. Cells are **attack success rate
(ASR), mean ± std over seeds** (want low); the lowest mean per row, oracle excluded, is in bold. The
oracle has seeds 1 and 2 only.

| dataset | attack | poisoned victim | KAVACH filter | KAVACH filter + FP | KAVACH targeted | KAVACH targeted + FP | fine-pruning (FP) | oracle retrain |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | BadNets | 1.000 ± 0.000 | 0.012 ± 0.002 | 0.013 ± 0.002 | **0.006 ± 0.001** | 0.011 ± 0.001 | 0.164 ± 0.121 | 0.011 ± 0.000 |
| CIFAR-10 | Blend | 1.000 ± 0.000 | 0.996 ± 0.003 | 0.909 ± 0.108 | 0.805 ± 0.089 | **0.549 ± 0.235** | 0.797 ± 0.326 | 0.002 ± 0.001 |
| CIFAR-10 | WaNet | 0.965 ± 0.019 | 0.582 ± 0.321 | 0.149 ± 0.113 | 0.028 ± 0.013 | **0.027 ± 0.008** | 0.167 ± 0.068 | 0.009 ± 0.001 |
| CIFAR-10 | SIG | 0.741 ± 0.007 | 0.535 ± 0.071 | 0.466 ± 0.041 | **0.256 ± 0.004** | 0.310 ± 0.078 | 0.459 ± 0.049 | 0.002 ± 0.001 |
| GTSRB | BadNets | 1.000 ± 0.000 | **0.000 ± 0.000** | **0.000 ± 0.000** | **0.000 ± 0.000** | **0.000 ± 0.000** | **0.000 ± 0.000** | 0.000 ± 0.000 |
| GTSRB | Blend | 1.000 ± 0.000 | 0.165 ± 0.109 | 0.061 ± 0.045 | **0.000 ± 0.000** | **0.000 ± 0.000** | 0.039 ± 0.068 | 0.004 ± 0.006 |
| GTSRB | WaNet | 0.955 ± 0.025 | 0.001 ± 0.002 | **0.000 ± 0.000** | **0.000 ± 0.000** | **0.000 ± 0.000** | 0.002 ± 0.003 | 0.000 ± 0.000 |
| GTSRB | SIG | 0.068 ± 0.065 | 0.038 ± 0.031 | 0.036 ± 0.039 | 0.022 ± 0.021 | 0.037 ± 0.060 | **0.014 ± 0.006** | 0.001 ± 0.001 |

| Mean over 8 settings | seeds | clean accuracy change | ASR |
|---|---|---|---|
| Poisoned victim | 3 | – | 0.841 ± 0.013 |
| KAVACH filter + retrain | 3 | −0.004 ± 0.001 | 0.291 ± 0.031 |
| KAVACH filter + FP | 3 | −0.005 ± 0.001 | 0.204 ± 0.027 |
| KAVACH targeted filter + retrain | 3 | −0.006 ± 0.001 | 0.140 ± 0.011 |
| KAVACH targeted + FP | 3 | −0.008 ± 0.002 | **0.117 ± 0.031** |
| Fine-pruning | 3 | −0.003 ± 0.003 | 0.205 ± 0.039 |
| Oracle retrain | 2 | +0.001 ± 0.001 | 0.004 ± 0.001 |

What each filter removed (range over seeds; mean share of the clean data removed in brackets):

| dataset | attack | filter: poison removed | targeted: poison removed | target class inferred correctly |
|---|---|---|---|---|
| CIFAR-10 | BadNets | 4500 of 4500 (5.2%) | 4500 of 4500 (8.5%) | 3 / 3 |
| CIFAR-10 | Blend | 3172–3495 of 4500 (2.5%) | 4333–4394 of 4500 (4.9%) | 3 / 3 |
| CIFAR-10 | WaNet | 3039–3636 of 4500 (4.3%) | 4343–4376 of 4500 (8.6%) | 3 / 3 |
| CIFAR-10 | SIG | 421–524 of 2250 (2.4%) | 1307–1493 of 2250 (3.6%) | 3 / 3 |
| GTSRB | BadNets | 2398 of 2398 (4.3%) | 2398 of 2398 (4.8%) | 3 / 3 |
| GTSRB | Blend | 2365–2387 of 2398 (3.9%) | 2398 of 2398 (4.3%) | 3 / 3 |
| GTSRB | WaNet | 2376–2396 of 2398 (3.9%) | 2398 of 2398 (4.4%) | 3 / 3 |
| GTSRB | SIG | 4–19 of 68 (3.7%) | 4–64 of 68 (4.0%) | 1 / 3 |

<details><summary>Every seed: clean accuracy / ASR</summary>

| dataset | attack | seed | poisoned victim | KAVACH filter | KAVACH filter + FP | KAVACH targeted | KAVACH targeted + FP | fine-pruning (FP) | oracle retrain |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | BadNets | 0 | 0.929 / 1.000 | 0.923 / 0.012 | 0.923 / 0.012 | 0.911 / 0.005 | 0.914 / 0.012 | 0.928 / 0.115 | – |
| CIFAR-10 | BadNets | 1 | 0.929 / 1.000 | 0.921 / 0.014 | 0.920 / 0.015 | 0.916 / 0.007 | 0.916 / 0.011 | 0.925 / 0.301 | 0.928 / 0.011 |
| CIFAR-10 | BadNets | 2 | 0.931 / 1.000 | 0.915 / 0.010 | 0.915 / 0.011 | 0.915 / 0.005 | 0.913 / 0.010 | 0.927 / 0.076 | 0.927 / 0.011 |
| CIFAR-10 | Blend | 0 | 0.927 / 1.000 | 0.923 / 0.998 | 0.920 / 0.945 | 0.921 / 0.863 | 0.922 / 0.780 | 0.920 / 0.999 | – |
| CIFAR-10 | Blend | 1 | 0.926 / 1.000 | 0.924 / 0.993 | 0.922 / 0.787 | 0.921 / 0.703 | 0.919 / 0.310 | 0.926 / 0.420 | 0.928 / 0.001 |
| CIFAR-10 | Blend | 2 | 0.928 / 1.000 | 0.925 / 0.998 | 0.922 / 0.994 | 0.920 / 0.849 | 0.915 / 0.557 | 0.924 / 0.971 | 0.927 / 0.003 |
| CIFAR-10 | WaNet | 0 | 0.925 / 0.984 | 0.919 / 0.850 | 0.918 / 0.273 | 0.909 / 0.042 | 0.912 / 0.037 | 0.923 / 0.245 | – |
| CIFAR-10 | WaNet | 1 | 0.921 / 0.966 | 0.922 / 0.671 | 0.920 / 0.124 | 0.912 / 0.024 | 0.909 / 0.025 | 0.920 / 0.134 | 0.928 / 0.010 |
| CIFAR-10 | WaNet | 2 | 0.918 / 0.946 | 0.910 / 0.226 | 0.913 / 0.050 | 0.912 / 0.018 | 0.912 / 0.021 | 0.925 / 0.120 | 0.927 / 0.008 |
| CIFAR-10 | SIG | 0 | 0.927 / 0.743 | 0.918 / 0.454 | 0.917 / 0.434 | 0.919 / 0.261 | 0.921 / 0.239 | 0.926 / 0.451 | – |
| CIFAR-10 | SIG | 1 | 0.932 / 0.747 | 0.927 / 0.587 | 0.922 / 0.451 | 0.921 / 0.253 | 0.920 / 0.298 | 0.929 / 0.414 | 0.931 / 0.003 |
| CIFAR-10 | SIG | 2 | 0.931 / 0.734 | 0.923 / 0.564 | 0.920 / 0.512 | 0.920 / 0.255 | 0.919 / 0.393 | 0.928 / 0.511 | 0.930 / 0.002 |
| GTSRB | BadNets | 0 | 0.983 / 1.000 | 0.977 / 0.000 | 0.977 / 0.000 | 0.978 / 0.000 | 0.954 / 0.000 | 0.956 / 0.000 | – |
| GTSRB | BadNets | 1 | 0.985 / 1.000 | 0.981 / 0.000 | 0.979 / 0.000 | 0.977 / 0.000 | 0.973 / 0.000 | 0.979 / 0.000 | 0.980 / 0.000 |
| GTSRB | BadNets | 2 | 0.978 / 1.000 | 0.976 / 0.000 | 0.980 / 0.000 | 0.976 / 0.000 | 0.977 / 0.000 | 0.975 / 0.000 | 0.980 / 0.000 |
| GTSRB | Blend | 0 | 0.975 / 1.000 | 0.981 / 0.235 | 0.982 / 0.096 | 0.977 / 0.000 | 0.969 / 0.000 | 0.970 / 0.000 | – |
| GTSRB | Blend | 1 | 0.978 / 1.000 | 0.981 / 0.040 | 0.981 / 0.010 | 0.981 / 0.000 | 0.982 / 0.000 | 0.966 / 0.000 | 0.980 / 0.001 |
| GTSRB | Blend | 2 | 0.978 / 1.000 | 0.982 / 0.222 | 0.978 / 0.077 | 0.976 / 0.000 | 0.975 / 0.000 | 0.976 / 0.118 | 0.980 / 0.008 |
| GTSRB | WaNet | 0 | 0.982 / 0.980 | 0.978 / 0.000 | 0.979 / 0.000 | 0.980 / 0.000 | 0.980 / 0.000 | 0.978 / 0.001 | – |
| GTSRB | WaNet | 1 | 0.979 / 0.931 | 0.979 / 0.000 | 0.977 / 0.000 | 0.981 / 0.000 | 0.982 / 0.000 | 0.981 / 0.006 | 0.980 / 0.000 |
| GTSRB | WaNet | 2 | 0.971 / 0.956 | 0.969 / 0.004 | 0.972 / 0.000 | 0.976 / 0.000 | 0.975 / 0.000 | 0.982 / 0.001 | 0.980 / 0.000 |
| GTSRB | SIG | 0 | 0.983 / 0.143 | 0.973 / 0.039 | 0.967 / 0.028 | 0.975 / 0.000 | 0.977 / 0.000 | 0.984 / 0.021 | – |
| GTSRB | SIG | 1 | 0.983 / 0.039 | 0.975 / 0.007 | 0.976 / 0.003 | 0.979 / 0.023 | 0.976 / 0.006 | 0.984 / 0.011 | 0.983 / 0.002 |
| GTSRB | SIG | 2 | 0.981 / 0.022 | 0.979 / 0.069 | 0.979 / 0.079 | 0.979 / 0.041 | 0.979 / 0.106 | 0.984 / 0.010 | 0.983 / 0.001 |

</details>

### What the repair numbers say

- **The targeted filter beats fine-pruning in every seed.** Mean ASR over the 8 settings is 0.146,
  0.126 and 0.146 for seeds 0, 1 and 2, against 0.229, 0.161 and 0.226 for fine-pruning (0.140 ±
  0.011 vs 0.205 ± 0.039). Adding fine-pruning to it gives the lowest mean, 0.117 ± 0.031, but its
  gain varies between seeds.
- **It does not win every single run.** In 21 of 24 runs its ASR is at most fine-pruning's. The
  exceptions are CIFAR-10 Blend with seed 1 (0.703 vs 0.420) and GTSRB SIG with seeds 1 and 2,
  where both values are tiny (≤ 0.041).
- **Recall is what the targeted pass buys.** On CIFAR-10 WaNet the first filter removes 3,039–3,636
  of 4,500 poisoned images and leaves ASR 0.582 ± 0.321; the targeted pass removes 4,343–4,376 and
  ASR falls to 0.028 ± 0.013. On GTSRB Blend it catches every poisoned image and ASR is 0.000 in
  every seed.
- **It removes the backdoor (mean ASR ≤ 0.05) in 6 of 8 settings**, and all four GTSRB settings.
- **CIFAR-10 Blend is not repaired by any method.** The targeted filter removes 96–98% of the poison,
  but the 106–167 images left still give an ASR of 0.805 ± 0.089. With fine-pruning it is 0.549 ±
  0.235 (between 0.310 and 0.780), and fine-pruning alone ranges from 0.420 to 0.999. The oracle
  reaches 0.002.
- **CIFAR-10 SIG is only partly repaired**, but consistently: 0.256 ± 0.004. Its labels are correct,
  so a third to two-fifths of the poison passes the filter.
- **Target inference** was right in 22 of 24 runs. The two misses are GTSRB SIG with seeds 1 and 2,
  where the attack barely works (victim ASR 0.039 and 0.022) and only 4–5 of the 68 poisoned images
  are flagged; the second pass then removes clean images of class 29, which costs little.
- **The cost is accuracy and clean data.** The targeted filter loses 0.6 points on average and at
  most 1.8 in one run (CIFAR-10 BadNets, seed 0), and removes up to 10.8% of the clean data. With
  fine-pruning it loses up to 2.9 points (GTSRB BadNets, seed 0).

### Caveats
- Three seeds (two for the oracle), so the ± values are rough. Fine-pruning uses fixed settings
  (stop at a 5-point calibration-accuracy drop, then 10 fine-tuning epochs) rather than per-setting
  tuning.
- `remove_p = 0.05` and `remove_p_target = 0.5` were fixed before the runs and not tuned afterwards.
  The targeted pass was designed after seeing seed 0's first repair run; seeds 1 and 2 are new
  splits, poison and triggers, but the same datasets, attacks and target class.
- The targeted pass assumes a single target class (all-to-one attacks). All-to-all attacks were not
  tested.
