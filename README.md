# IITB-Corridor UVAD Experiments: MLE-UVAD, GANomaly, and Reconstruction-AUC Probe

This repository collects several fully-unsupervised / one-class video anomaly detection experiments on the **IITB-Corridor** dataset under a shared pickle-based data format.

It contains three main parts:

1. **MLE-UVAD and fully-unsupervised baselines**: the main reconstruction / feature-based benchmark pipeline.
2. **GANomaly single-frame baseline**: a separate one-class adversarial baseline trained only on normal frames.
3. **Reconstruction-AUC probe for MLE-UVAD**: an experimental diagnostic script that compares latent-space separability with reconstruction-based anomaly detectability.

---

## 1. MLE-UVAD and fully-unsupervised baselines

### 1.1 Overview

**MLE-UVAD** regularizes a convolutional autoencoder with a minimal-latent-entropy-style loss and evaluates anomaly detection through per-frame reconstruction quality. The repository also includes five fully-unsupervised baselines evaluated on the same IITB-Corridor pickle format so that AUC numbers are easier to compare across methods.

The codebase is organized into two independent pipelines:

| Pipeline | Main files | Entry point |
|---|---|---|
| Reconstruction-based pipeline | `mle_model.py`, `main.py`, `baseline_gcl.py`, `baseline_dast.py`, `baseline_roadmap.py`, `baseline_tmae.py` | `corridor.py` |
| Feature-based pipeline | `Funad_probe.py` | `Funad_probe.py` |

### 1.2 Repository structure

```text
.
├── README.md
│
├── mle_model.py                # Proposed MLE-UVAD model: ConvAutoencoder + OptimizedMLELoss
├── main.py                     # Training/evaluation routines for MLE + reconstruction baselines
├── corridor.py                 # Main CLI for GCL / DAST / ROADMAP / TMAE
│
├── baseline_gcl.py             # Baseline 1: Generative Cooperative Learning
├── baseline_dast.py            # Baseline 2: DAST, ConvLSTM future-frame prediction
├── baseline_roadmap.py         # Baseline 3: ROADMAP, ConvGRU future-frame prediction
├── baseline_tmae.py            # Baseline 4: Temporal Masked Autoencoder
│
├── Funad_probe.py              # Baseline 5: FUN-AD feature-based pipeline
│
├── config.py                   # GANomaly paths and hyperparameters
├── dataset.py                  # GANomaly pkl loader and OCC split
├── models.py                   # GANomaly NetG / NetD
├── train.py                    # GANomaly training loop
├── evaluate.py                 # GANomaly scoring and AUC evaluation
├── auc_from_npz.py             # Offline AUC recomputation for GANomaly scores
│
└── recon_auc_probe.py          # MLE reconstruction-AUC diagnostic probe
```

### 1.3 Included baselines

| # | Method | File | Family | Temporal? |
|---|---|---|---|---|
| 1 | **GCL** — Generative Cooperative Learning | `baseline_gcl.py` | Reconstruction, generator + discriminator | No |
| 2 | **DAST** | `baseline_dast.py` | Future-frame prediction, ConvLSTM | Yes, window `T` |
| 3 | **ROADMAP** | `baseline_roadmap.py` | Future-frame prediction, ConvGRU | Yes, window `T` |
| 4 | **TMAE** — Temporal Masked Autoencoder | `baseline_tmae.py` | Masked temporal reconstruction, Transformer | Yes, window `T` |
| 5 | **FUN-AD** | `Funad_probe.py` | ResNet50 patch features + IRMB | No |

Baselines 1–4 are launched through `corridor.py`. FUN-AD is launched separately because it uses ResNet50 patch embeddings rather than raw-frame reconstruction.

### 1.4 Data format

All main entry points consume a single `.pkl` file. The pickle can be either a direct class-keyed dictionary:

```python
{
    "Normal":   ndarray (N_normal, H, W, C),
    "Fighting": ndarray (N_fight,  H, W, C),
    "Chasing":  ndarray (N_chase,  H, W, C),
    ...
}
```

or a nested wrapper:

```python
{
    "data": {
        "Normal":   ndarray (N_normal, H, W, C),
        "Fighting": ndarray (N_fight,  H, W, C),
        "Chasing":  ndarray (N_chase,  H, W, C),
        ...
    }
}
```

`Normal` is the default clean class key. Each anomaly class is mixed with the clean frames to form an unlabeled training/evaluation set. The anomaly labels are used only for computing AUC during evaluation, not for supervised training.

### 1.5 Run reconstruction baselines

```bash
python corridor.py \
    --pkl /path/to/corridor.pkl \
    --anomalies Fighting Chasing Loitering \
    --baselines gcl dast roadmap tmae \
    --clean_key Normal \
    --clean_count 5000 \
    --anomaly_count 500 \
    --resize_to 280x480 \
    --epochs 50 \
    --batch_size 128 \
    --T 5 \
    --outdir baseline_corridor_results
```

Key arguments:

| Argument | Meaning | Default |
|---|---|---|
| `--pkl` | Path to dataset pickle | required |
| `--anomalies` | One or more anomaly class keys to evaluate | required |
| `--baselines` | Subset of `gcl dast roadmap tmae` | all four |
| `--clean_key` | Clean / normal class key | `Normal` |
| `--clean_count` | Number of clean frames to use | `5000` |
| `--anomaly_count` | Number of anomaly frames per anomaly class | `500` |
| `--resize_to` | Target `HxW`; both dimensions should be divisible by 8 | `280x480` |
| `--T` | Temporal window for DAST / ROADMAP / TMAE | `5` |
| `--batch_size` | Batch size | `128` |
| `--outdir` | Output directory | `baseline_corridor_results` |

The reconstruction pipeline reports per-anomaly, per-baseline PCC-AUC and MSE-AUC. Summaries are written to:

```text
<outdir>/baseline_corridor_summary.json
```

### 1.6 Run FUN-AD

```bash
python Funad_probe.py \
    --pkl /path/to/corridor.pkl \
    --anomalies Fighting Chasing Loitering \
    --clean_key Normal \
    --clean_count 5000 \
    --anomaly_count 500 \
    --resize_to 224x224 \
    --epochs 30 \
    --batch_size 8 \
    --tau_b 0.1 --tau_n 0.5 --tau_c 0.9 \
    --memory_bank_size 8192 \
    --outdir funad_probe
```

FUN-AD extracts ResNet50 patch features, trains a small Local-Net with an Iteratively-Reconstructed Memory Bank, and rebuilds the memory bank at each training iteration. Per-anomaly summaries are written to:

```text
<outdir>/all_configs_summary.json
<outdir>/all_configs_summary.csv
```

### 1.7 Scoring convention

For reconstruction-based methods, each frame receives reconstruction-quality scores such as:

- **PCC**: Pearson correlation between input and reconstruction.
- **MSE**: mean squared error between input and reconstruction.

Frame-level scores are compared against anomaly labels with ROC-AUC. The best epoch is selected automatically. FUN-AD reports a sign-invariant image-level AUC based on patch-distance scores.

### 1.8 Memory note

Temporal baselines such as DAST, ROADMAP, and TMAE use clips of shape `(T, C, H, W)`, so they consume roughly `T` times more memory than single-frame methods. If GPU memory is limited, reduce `--batch_size`, reduce `--resize_to`, or run fewer temporal baselines at once.

---

## 2. GANomaly single-frame baseline

### 2.1 Overview

The GANomaly baseline is implemented as a single-frame one-class anomaly detection method on IITB-Corridor. It trains only on normal frames and scores each test frame independently using latent reconstruction error.

GANomaly is useful as a non-temporal baseline because it does not require optical flow, temporal windows, or future-frame prediction.

### 2.2 Method

GANomaly uses an encoder-decoder-encoder generator:

```text
x ──Ge──► z ──Gd──► x_hat ──E──► z_hat
```

where:

- `Ge` encodes the input frame `x` into latent vector `z`.
- `Gd` reconstructs the image as `x_hat`.
- `E` re-encodes `x_hat` into `z_hat`.
- The anomaly score is the latent reconstruction error `||z - z_hat||`.

A DCGAN-style discriminator supplies feature-matching adversarial supervision. The implementation is configured for `64x64` frame inputs.

The generator loss follows:

```text
w_adv * feature_matching + w_con * L1(x, x_hat) + w_enc * L2(z, z_hat)
```

Default weights:

```text
w_adv = 1
w_con = 50
w_enc = 1
```

### 2.3 GANomaly-specific data split

GANomaly reads the same pickle-style data but uses a one-class training split:

| Split | Content | Label |
|---|---|---|
| Train | First `TRAIN_RATIO` portion of `Normal` | normal only |
| Test | Remaining `Normal` + all anomaly frames | `0 = normal`, `1 = anomaly` |

Test frames are concatenated as:

```text
[held-out Normal] + [each anomaly class in ANOMALY_CLASSES order]
```

This ordering enables both overall frame-level AUC and per-class AUC.

The IITB-Corridor anomaly classes used by this baseline are:

```text
CarryObject, Fighting, Chasing, Hiding, Loitering,
Protest, PlayingWithBall, SuddenRunning, BagExchange, Cycling
```

### 2.4 Usage

First update paths and hyperparameters in `config.py`, especially:

```python
PKL_PATH = "/path/to/corridor.pkl"
WORK_DIR = "/path/to/output/workdir"
```

Then run:

```bash
# 1. Train on normal frames only
python train.py

# 2. Evaluate overall and per-class AUC; writes results/scores.npz
python evaluate.py

# 3. Optional: recompute AUC offline from saved scores
python auc_from_npz.py results/scores.npz
```

Important hyperparameters in `config.py`:

| Hyperparameter | Meaning | Typical value |
|---|---|---|
| `IMG_SIZE` | Input image size | `64` |
| `NZ` | Latent dimension | `100` |
| `EPOCHS` | Training epochs | `20` |
| `BATCH_SIZE` | Batch size | `64` |
| `LR` | Learning rate | `2e-4` |
| `W_ADV` | Adversarial feature-matching weight | `1` |
| `W_CON` | Image reconstruction weight | `50` |
| `W_ENC` | Latent reconstruction weight | `1` |
| `SEED` | Random seed | `42` |

### 2.5 Scoring convention

Each test frame receives one scalar score: the per-sample mean L1 latent error between `z` and `z_hat`. Scores may be min-max normalized, which does not change ROC-AUC. Evaluation reports:

- overall frame-level ROC-AUC;
- per-class ROC-AUC, comparing each anomaly class against held-out normal frames;
- `results/scores.npz`, containing saved `scores` and `labels` for offline analysis.

### 2.6 Notes before reuse

- `config.py` may contain cluster-specific absolute paths. Replace these before running in a new environment.
- `auc_from_npz.py` may assume a fixed number of anomaly frames per class. If your class counts differ, prefer the per-class AUC reported by `evaluate.py`, or update the offline script accordingly.
- GANomaly reports frame-level detection AUC from latent reconstruction error. This is not directly the same as latent-space separability AUC used in diagnostic probes.

---

## 3. Reconstruction-AUC probe for MLE-UVAD

### 3.1 Goal

`recon_auc_probe.py` is a diagnostic script for closing the loop between two questions:

1. Does MLE regularization reshape or compress the latent geometry?
2. Does that latent change actually improve downstream reconstruction-based anomaly detection?

Earlier latent probes focused mainly on latent geometry, such as LDA AUC in the latent space. This script extends the analysis by also tracking reconstruction-based anomaly scores, including PCC and MSE, at every epoch.

The headline comparison is:

```text
latent geometry change, measured by LDA AUC
        vs.
downstream anomaly detectability, measured by PCC-AUC and MSE-AUC
```

### 3.2 Experimental hypothesis

The probe is designed around the skip-connection question:

| Configuration | Expected behavior |
|---|---|
| `skip off + lambda > 0` | MLE compresses the latent representation, forcing anomalies toward normal-style reconstruction. Reconstruction error should increase for anomalies, so reconstruction AUC may improve. |
| `skip on + lambda > 0` | MLE may still compress the latent representation, but the decoder can bypass the latent through the encoder feature skip. Reconstruction AUC may not improve even if latent LDA AUC changes. |

In other words, the script tests whether the MLE effect survives into the actual reconstruction output, not only into the latent space.

### 3.3 Model used in the probe

The script defines a compact convolutional autoencoder named `ProbeCAE`:

- three strided convolution blocks in the encoder;
- a fully connected latent bottleneck;
- a fully connected decoder projection;
- three transposed-convolution decoder blocks;
- optional decoder skip connection: `h = h + x_enc`.

The input height and width must both be divisible by 8 because the encoder downsamples three times by a factor of 2.

The MLE term is implemented by `MLELoss`, using pairwise latent distances and a Gaussian potential controlled by `--mle_sigma`.

### 3.4 Data format

The probe accepts the same direct or nested pickle format:

```python
{
    "Normal": ndarray (N_normal, H, W, C),
    "Fighting": ndarray (N_fight, H, W, C),
    ...
}
```

or:

```python
{
    "data": {
        "Normal": ndarray (N_normal, H, W, C),
        "Fighting": ndarray (N_fight, H, W, C),
        ...
    }
}
```

For each anomaly class, the script builds a mixed dataset:

```text
[clean frames] + [one anomaly class]
```

with labels:

```text
0 = clean
1 = anomaly
```

### 3.5 Usage

Single configuration:

```bash
python recon_auc_probe.py \
    --pkl /path/to/subset_images.pkl \
    --anomalies Fighting \
    --lambdas 1.0 \
    --skip_options off \
    --epochs 30
```

Sweep over multiple anomalies, lambda values, and skip settings:

```bash
python recon_auc_probe.py \
    --pkl /path/to/subset_images.pkl \
    --anomalies Fighting Chasing PlayingWithBall \
    --lambdas 0.0 0.1 1.0 \
    --skip_options on off \
    --clean_key Normal \
    --clean_count 5000 \
    --anomaly_count 500 \
    --resize_to 144x256 \
    --epochs 30 \
    --batch_size 128 \
    --latent_dim 32 \
    --lr 5e-4 \
    --mle_sigma 0.1 \
    --outdir recon_auc_probe
```

### 3.6 Key arguments

| Argument | Meaning | Default |
|---|---|---|
| `--pkl` | Path to dataset pickle | required |
| `--anomalies` | One or more anomaly class keys | required |
| `--clean_key` | Clean class key | `Normal` |
| `--lambdas` | MLE weights to test; `0.0` is vanilla AE | `0.0 1.0` |
| `--skip_options` | Whether to enable decoder skip: `on`, `off`, or both | `on off` |
| `--clean_count` | Number of clean frames to use | `5000` |
| `--anomaly_count` | Number of anomaly frames per class | `500` |
| `--resize_to` | Target `HxW`; both dimensions must be divisible by 8 | `144x256` |
| `--epochs` | Training epochs per configuration | `30` |
| `--batch_size` | Batch size | `128` |
| `--latent_dim` | Latent dimension | `32` |
| `--lr` | Adam learning rate | `5e-4` |
| `--mle_sigma` | Gaussian bandwidth in MLE loss | `0.1` |
| `--log_every` | Console logging frequency | `5` |
| `--seed` | Random seed | `42` |
| `--outdir` | Root output directory | `recon_auc_probe` |
| `--device` | `cuda` or `cpu` | auto-detected |

### 3.7 Outputs

For each `(anomaly, skip, lambda)` configuration, the script creates a directory named like:

```text
<outdir>/<Anomaly>_skipOn_lam1
<outdir>/<Anomaly>_skipOff_lam0.1
```

Each configuration directory contains:

| File | Meaning |
|---|---|
| `metrics_over_epochs.csv` | Per-epoch loss, latent AUC, reconstruction AUC, PCC/MSE gaps, latent scale |
| `metrics_curves.png` | Four-panel diagnostic plot: losses, latent-vs-recon AUC, PCC clean/anomaly curves, latent std |
| `score_histograms_best.png` | Clean/anomaly PCC and MSE distributions at the epoch with best PCC-AUC |
| `score_histograms_final.png` | Clean/anomaly PCC and MSE distributions at the final epoch |
| `score_histograms_max_pcc_gap.png` | Histograms at the epoch with the largest clean-anomaly PCC mean gap |
| `final_scores.npz` | Final-epoch raw `pcc`, `mse`, and `y` arrays |
| `max_pcc_gap_scores.npz` | Raw scores for the max-PCC-gap epoch |
| `summary.json` | Best/final AUC values and key diagnostic statistics |

Across all configurations, the root output directory also contains:

```text
<outdir>/all_configs_summary.json
<outdir>/all_configs_summary.csv
```

### 3.8 Metrics and interpretation

The probe reports three main AUC-style metrics:

| Metric | Meaning | How to read it |
|---|---|---|
| `LDA-AUC` | Linear separability of clean vs anomaly in latent space | Diagnostic only; high means latent classes are linearly separable |
| `PCC-AUC` | Reconstruction detectability using negative PCC as anomaly score | Higher means anomaly frames reconstruct less similarly than clean frames |
| `MSE-AUC` | Reconstruction detectability using MSE as anomaly score | Higher means anomaly frames have larger reconstruction error |

The script uses sign-invariant AUC for diagnostic separability. Therefore, an AUC below 0.5 is flipped to `1 - AUC`; this measures separation strength rather than assuming a fixed score direction.

The most important plot is the upper-right panel of `metrics_curves.png`, which compares:

```text
LDA-AUC in latent space
PCC-AUC from reconstruction
MSE-AUC from reconstruction
```

A useful expected pattern is:

- If `skip off + lambda > 0` lowers latent separability but raises reconstruction AUC, MLE is likely helping downstream detection through the bottleneck.
- If `skip on + lambda > 0` changes latent geometry but does not raise reconstruction AUC, the skip connection may be bypassing the MLE-compressed latent representation.

---

## 4. Environment and dependencies

The full project may require the following Python packages:

```text
torch
torchvision
numpy
scikit-learn
opencv-python
matplotlib
scipy
audtorch
tqdm
seaborn
```

For `recon_auc_probe.py`, the core dependencies are:

```text
torch
numpy
scikit-learn
opencv-python
matplotlib
```

A typical installation command is:

```bash
pip install torch torchvision numpy scikit-learn opencv-python matplotlib scipy audtorch tqdm seaborn
```

On a cluster, install packages inside the same Python/conda environment used by the `sbatch` job.

---

## 5. Recommended workflow

A practical experiment order is:

```text
1. Verify the pkl keys and frame shapes.
2. Run a small reconstruction-baseline test with one anomaly class.
3. Run GANomaly as a single-frame OCC reference baseline.
4. Run FUN-AD separately if feature-based comparison is needed.
5. Run recon_auc_probe.py to diagnose whether MLE improves reconstruction-based detectability.
6. Compare frame-level AUCs only when the same data split, scoring convention, and frame counts are used.
```

Example sanity check for a pickle:

```python
import pickle

with open('/path/to/corridor.pkl', 'rb') as f:
    raw = pickle.load(f)

data = raw['data'] if isinstance(raw, dict) and 'data' in raw else raw
for k, v in data.items():
    print(k, v.shape, v.dtype)
```

---

## 6. Important notes

- Keep `clean_key` consistent. The default is `Normal`.
- Make sure `--resize_to` dimensions are divisible by 8 for autoencoder-based models.
- Do not directly compare frame-level reconstruction AUC with latent-space LDA AUC unless the difference is clearly stated.
- When comparing methods, keep the same anomaly classes, frame counts, resizing, and random seed whenever possible.
- GANomaly, reconstruction baselines, FUN-AD, and the reconstruction-AUC probe use related but not identical scoring conventions. Always report which score is being used.
- Temporal baselines can require much smaller batch sizes than single-frame baselines.

---

## 7. Reference

Akcay, S., Atapour-Abarghouei, A., & Breckon, T. P. (2018). *GANomaly: Semi-Supervised Anomaly Detection via Adversarial Training.* ACCV 2018.
