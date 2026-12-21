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

Each run writes `bench_results/<dataset>_<attack>_<arch>_s<seed>.json` with the config, the
protocol, dataset sizes, victim and trusted-model accuracy and ASR, every detector's metrics,
KAVACH's operating point (p < 0.01: flagged count, precision, recall), the discovered hotspots
and timings.

## Results

Kaggle T4, seed 0, ResNet-18, 30 epochs, target class 0. Cells are **AUROC / TPR at 5% FPR** for
finding the poisoned training samples (higher is better; best AUROC per row in bold). Trusted-model
clean accuracy: 0.697 on CIFAR-10 (trained on 4,000 images) and 0.867 on GTSRB (2,131 images).

| dataset | attack | victim acc | ASR | KAVACH | Spectral Sig. | Activation Clust. | STRIP |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | BadNets | 0.929 | 1.000 | **1.000 / 1.00** | 0.714 / 0.09 | 0.385 / 0.00 | 0.617 / 0.03 |
| CIFAR-10 | Blend | 0.927 | 1.000 | **0.962 / 0.82** | 0.880 / 0.06 | 0.573 / 0.00 | 0.100 / 0.00 |
| CIFAR-10 | WaNet | 0.925 | 0.984 | 0.927 / 0.67 | 0.765 / 0.24 | **0.999 / 1.00** | 0.427 / 0.01 |
| CIFAR-10 | SIG (clean-label) | 0.927 | 0.743 | 0.782 / 0.33 | 0.848 / 0.36 | **1.000 / 1.00** | 0.494 / 0.05 |
| GTSRB | BadNets | 0.983 | 1.000 | **1.000 / 1.00** | 0.222 / 0.00 | 0.548 / 0.00 | 0.391 / 0.00 |
| GTSRB | Blend | 0.975 | 1.000 | **0.995 / 0.99** | 0.151 / 0.00 | 0.574 / 0.01 | 0.255 / 0.00 |
| GTSRB | WaNet | 0.982 | 0.980 | **0.997 / 1.00** | 0.291 / 0.00 | 0.534 / 0.04 | 0.463 / 0.04 |
| GTSRB | SIG (clean-label) | 0.983 | 0.143 | **0.881 / 0.35** | 0.705 / 0.12 | 0.785 / 0.38 | 0.523 / 0.00 |

Summary over all 8 settings:

| | KAVACH | Spectral Sig. | Activation Clust. | STRIP |
|---|---|---|---|---|
| Mean AUROC | **0.943** | 0.572 | 0.675 | 0.409 |
| Worst-case AUROC | **0.782** | 0.151 | 0.385 | 0.100 |
| Best in row | **6 / 8** | 0 | 2 | 0 |

### What the numbers say

- **KAVACH is the only consistent detector.** Its AUROC is ≥ 0.88 in 7 of 8 settings, and its worst
  case is 0.782. Every baseline drops below 0.5 (worse than chance) somewhere.
- **Dirty-label attacks (BadNets, Blend, WaNet):** best AUROC in 5 of 6. At 5% FPR it recovers
  67–100% of the poisoned samples. The attacks themselves fully worked (ASR 0.98–1.00) while clean
  accuracy stayed normal (0.93–0.98), so the victim gives no outward sign of being backdoored.
- **BadNets** is caught perfectly on both datasets (AUROC 1.000, TPR 1.00), and the hotspot miner
  locates the patch from the data alone.
- **Activation Clustering wins CIFAR-10 WaNet and SIG** (≈ 1.000). On the same dataset it scores
  0.385 on BadNets. In CIFAR-10's target class, poison is about half of the class (4,500 of 9,000;
  SIG 2,250 of 4,500). AC splits the class cleanly, but "the smaller cluster is the poison" is then
  close to a coin flip, so it is either near-perfect or below chance. KAVACH does not depend on
  which side of a split is smaller.
- **SIG (clean-label)** is KAVACH's expected weak spot: labels are correct, so the label statistic
  has little to work with (CIFAR-10 0.782). On GTSRB the attack mostly failed (ASR 0.143, only 68
  poisoned images, because target class 0 is tiny), so that row says little.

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
- **One seed**, so no error bars yet. A first Colab run (with the old AC) gave KAVACH numbers
  within ±0.04 AUROC of these.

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

More seeds, with mean ± std tables: [`notebooks/kavach_seeds_kaggle.ipynb`](../notebooks/kavach_seeds_kaggle.ipynb)
runs detection and repair (with the oracle) for seeds 1 and 2, one per GPU. `kavach bench summary
--results bench_results` builds the tables from every result file in the folder.

### Repair results

Kaggle T4, seed 0, same victims as the detection results. Cells are **clean accuracy / ASR** (want
accuracy high, ASR low); the lowest ASR per row, oracle excluded, is in bold.

| dataset | attack | poisoned victim | KAVACH filter | KAVACH filter + FP | KAVACH targeted | KAVACH targeted + FP | fine-pruning (FP) | oracle retrain |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | BadNets | 0.929 / 1.000 | 0.923 / 0.012 | 0.923 / 0.012 | **0.911 / 0.005** | 0.914 / 0.012 | 0.928 / 0.115 | 0.926 / 0.012 |
| CIFAR-10 | Blend | 0.927 / 1.000 | 0.923 / 0.998 | 0.920 / 0.945 | 0.921 / 0.863 | **0.922 / 0.780** | 0.920 / 0.999 | 0.926 / 0.001 |
| CIFAR-10 | WaNet | 0.925 / 0.984 | 0.919 / 0.850 | 0.918 / 0.273 | 0.909 / 0.042 | **0.912 / 0.037** | 0.923 / 0.245 | 0.926 / 0.013 |
| CIFAR-10 | SIG | 0.927 / 0.743 | 0.918 / 0.454 | 0.917 / 0.434 | 0.919 / 0.261 | **0.921 / 0.239** | 0.926 / 0.451 | 0.930 / 0.003 |
| GTSRB | BadNets | 0.983 / 1.000 | **0.977 / 0.000** | **0.977 / 0.000** | **0.978 / 0.000** | **0.954 / 0.000** | **0.956 / 0.000** | 0.984 / 0.000 |
| GTSRB | Blend | 0.975 / 1.000 | 0.981 / 0.235 | 0.982 / 0.096 | **0.977 / 0.000** | **0.969 / 0.000** | **0.970 / 0.000** | 0.984 / 0.000 |
| GTSRB | WaNet | 0.982 / 0.980 | **0.978 / 0.000** | **0.979 / 0.000** | **0.980 / 0.000** | **0.980 / 0.000** | 0.978 / 0.001 | 0.984 / 0.000 |
| GTSRB | SIG | 0.983 / 0.143 | 0.973 / 0.039 | 0.967 / 0.028 | **0.975 / 0.000** | **0.977 / 0.000** | 0.984 / 0.021 | 0.981 / 0.001 |

What each filter removed:

| dataset | attack | filter: poison removed (clean lost) | targeted: poison removed (clean lost) |
|---|---|---|---|
| CIFAR-10 | BadNets | 4500/4500 (4.2%) | 4500/4500 (7.6%) |
| CIFAR-10 | Blend | 3172/4500 (1.9%) | 4333/4500 (4.5%) |
| CIFAR-10 | WaNet | 3039/4500 (5.3%) | 4373/4500 (10.8%) |
| CIFAR-10 | SIG | 421/2250 (1.8%) | 1493/2250 (3.1%) |
| GTSRB | BadNets | 2398/2398 (2.8%) | 2398/2398 (3.4%) |
| GTSRB | Blend | 2365/2398 (3.6%) | 2398/2398 (4.0%) |
| GTSRB | WaNet | 2396/2398 (3.8%) | 2398/2398 (4.2%) |
| GTSRB | SIG | 19/68 (3.5%) | 64/68 (3.7%) |

The attacker's target class (0) was inferred correctly in all 8 settings, from the flags alone.

| Mean over 8 settings | clean accuracy change | ASR |
|---|---|---|
| Poisoned victim | – | 0.856 |
| KAVACH filter + retrain | −0.005 | 0.324 |
| KAVACH filter + FP | −0.006 | 0.224 |
| KAVACH targeted filter + retrain | −0.008 | 0.146 |
| KAVACH targeted + FP | −0.010 | **0.134** |
| Fine-pruning | −0.006 | 0.229 |
| Oracle retrain | +0.001 | 0.004 |

_The oracle column comes from the first repair run; the second run, which added the targeted and + FP
variants, did not repeat it. The methods present in both runs (victim, filter, fine-pruning) gave
identical numbers._

### What the repair numbers say

- **The targeted filter has the lowest mean ASR of the single methods:** 0.146, vs 0.229 for
  fine-pruning and 0.324 for the untargeted filter. Adding fine-pruning lowers it slightly further, to
  0.134. Its ASR is no higher than fine-pruning's in any of the 8 settings.
- **Recall is what changed.** On CIFAR-10 WaNet the poison removed rises from 3,039 to 4,373 of 4,500,
  and ASR falls from 0.850 to 0.042. On GTSRB Blend the last 33 poisoned images are caught, and ASR
  falls from 0.235 to 0.000.
- **The targeted filter brings all four GTSRB attacks to ASR 0.000.** SIG says little here: it was weak to
  begin with (0.143).
- **CIFAR-10 Blend is not repaired by any method.** The targeted filter removes 96% of the poison, but
  the 167 images left still give an ASR of 0.863 (0.780 with fine-pruning). The oracle reaches 0.001.
- **CIFAR-10 SIG is only partly repaired** (0.743 → 0.261). Its labels are correct, so about a third of
  the poison passes the filter.
- **The cost is accuracy.** The targeted filter loses 0.8 points on average and 1.8 at worst (CIFAR-10
  BadNets), and discards up to 10.8% of the clean data. With fine-pruning it loses 1.0 on average and
  2.9 at worst (GTSRB BadNets). Where the first filter already caught everything (BadNets), the second
  pass only costs clean data.

### Caveats
- One seed. Fine-pruning uses fixed settings (stop at a 5-point calibration-accuracy drop, then 10
  fine-tuning epochs) rather than per-setting tuning.
- `remove_p = 0.05` was fixed before the first run, and `remove_p_target = 0.5` before the second;
  neither was tuned afterwards. The targeted pass itself was designed after seeing the first run's
  failures on these same settings, so its gain still needs confirming on other seeds, datasets or
  target classes.
- The targeted pass assumes a single target class (all-to-one attacks). All-to-all attacks were not
  tested.
