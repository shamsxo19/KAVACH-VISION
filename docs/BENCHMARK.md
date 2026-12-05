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

First full run: Colab T4, seed 0, ResNet-18, 30 epochs, target class 0. Cells are **AUROC / TPR at 5% FPR**
for finding the poisoned training samples (higher is better; best AUROC per row in bold).

| dataset | attack | victim acc | ASR | KAVACH | Spectral Sig. | Activation Clust.† | STRIP |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | BadNets | 0.928 | 1.000 | **1.000 / 1.00** | 0.762 / 0.10 | 0.500 / 0.00 | 0.711 / 0.06 |
| CIFAR-10 | Blend | 0.928 | 1.000 | **0.961 / 0.81** | 0.864 / 0.04 | 0.500 / 0.00 | 0.115 / 0.00 |
| CIFAR-10 | WaNet | 0.924 | 0.985 | **0.930 / 0.67** | 0.766 / 0.23 | 0.500 / 0.00 | 0.443 / 0.02 |
| CIFAR-10 | SIG (clean-label) | 0.929 | 0.757 | 0.797 / 0.30 | **0.860 / 0.38** | 0.500 / 0.00 | 0.548 / 0.08 |
| GTSRB | BadNets | 0.983 | 1.000 | **1.000 / 1.00** | 0.191 / 0.00 | 0.878 / 0.00 | 0.415 / 0.00 |
| GTSRB | Blend | 0.976 | 1.000 | **0.996 / 0.99** | 0.166 / 0.00 | 0.742 / 0.00 | 0.092 / 0.00 |
| GTSRB | WaNet | 0.985 | 0.980 | **0.996 / 1.00** | 0.284 / 0.00 | 0.917 / 0.04 | 0.460 / 0.03 |
| GTSRB | SIG (clean-label) | 0.984 | 0.189 | **0.917 / 0.34** | 0.649 / 0.15 | 0.429 / 0.00 | 0.528 / 0.00 |

† Produced by an earlier Activation Clustering implementation; see "Caveats". The code is fixed,
and this column will be replaced after the re-run.

### What the numbers say

- **Dirty-label attacks (BadNets, Blend, WaNet):** KAVACH has the best AUROC on all six, 0.93–1.00.
  At 5% FPR it recovers 67–100% of the poisoned samples, against at most 23% for the best baseline.
  The attacks themselves fully worked (ASR 0.98–1.00) while clean accuracy stayed normal
  (0.92–0.99), so the victim gives no outward sign of being backdoored.
- **BadNets** is caught perfectly on both datasets (AUROC 1.000, TPR 1.00). The hotspot miner
  locates the patch from the data alone.
- **WaNet** has no patch; it is a smooth, nearly invisible warp. It is still found (0.930 / 0.996),
  because a relabelled image disagrees with what the trusted model sees.
- **SIG (clean-label)** is KAVACH's expected weak spot: the labels are correct, so the label
  statistic has little to work with. On CIFAR-10, Spectral Signatures beats it (0.860 vs 0.797).
  On GTSRB the attack mostly failed (ASR 0.189), so that row says little about detection.

### Caveats (read before quoting the numbers)

- **KAVACH uses extra information.** It assumes a small trusted clean set (10% of the training
  data); the baselines only see the poisoned set and the victim model. This is the setting KAVACH
  is designed for, but the comparison is not like-for-like.
- **† Activation Clustering, first run:** the implementation skipped any class whose smaller
  cluster held ≥ 35% of the samples. On CIFAR-10, poison makes up about half of target class 0
  (4,500 clean + 4,500 poisoned), so the target class was skipped and every score was 0 (AUROC
  exactly 0.500). This was a flaw in our implementation, not in the method. The gate has been
  replaced by silhouette weighting (`kavach/bench/detect.py`, with a test for the half-poisoned
  case); the AC column will be updated from a re-run.
- **Spectral Signatures below 0.5 on GTSRB** is real, not a bug. GTSRB class 0 has only ~135
  clean training images but receives ~2,400 poisoned ones, so poison is ~95% of the class. The
  "outlier" direction then points at the clean minority, and the ranking flips. SS assumes poison
  is a minority of its class.
- **STRIP** is a test-time input filter, used here for training-set screening as in the
  literature. The Blend trigger is diluted by the superimposition STRIP uses, so Blend scores
  below 0.5.
- **One seed** so far, without error bars.
