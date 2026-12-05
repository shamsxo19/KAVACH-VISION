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
| Oracle retrain (upper bound) | Retrain without exactly the poisoned samples |

Reported: clean accuracy and ASR for each model, how much poison the filter removed and the fraction
of clean data lost.

```bash
kavach bench repair --datasets cifar10 gtsrb --epochs 30 --oracle --out bench_results --skip-existing
kavach bench repair-table --results bench_results
```

On Kaggle: [`notebooks/kavach_repair_kaggle.ipynb`](../notebooks/kavach_repair_kaggle.ipynb).

### Repair results

_Pending: the grid runs on a Kaggle T4 (about 3 hours)._
