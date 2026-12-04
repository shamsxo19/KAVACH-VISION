# KAVACH-Bench: poisoned-sample detection on standard datasets

KAVACH's data-integrity ideas are measured against published defenses on real datasets,
using the standard backdoor-research protocol.

## Protocol

| | |
|---|---|
| Datasets | CIFAR-10 (50k/10k, 10 classes), GTSRB (39k/12.6k, 43 classes, resized to 32×32) |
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
| Activation Clustering (Chen et al., 2018) | Victim's penultimate features | Per class, PCA(10) + 2-means; how close each sample is to the smaller cluster |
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

_Pending: the full grid runs on a Colab T4 (about 10 minutes per experiment)._
