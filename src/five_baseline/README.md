# MLE-UVAD: Minimal Latent Entropy Autoencoder for Fully Unsupervised Video Anomaly Detection

This repository contains the implementation of **MLE-UVAD** together with five
fully-unsupervised video-anomaly-detection baselines, all evaluated on the
**IITB-Corridor** dataset under a single shared data format.

The proposed method (MLE-UVAD) regularizes a convolutional autoencoder with an
MLE-based latent-entropy term and scores anomalies from per-frame reconstruction
quality. The five baselines reproduce competing UVAD approaches under the same
data split so that their AUC numbers are directly comparable to ours.

---

## 1. Repository structure

```text
.
├── README.md
│
├── mle_model.py                # Proposed MLE-UVAD model (ConvAutoencoder + OptimizedMLELoss)
├── main.py                     # Training/eval routines for MLE + 4 reconstruction baselines
├── corridor.py                 # >>> Main CLI entry point for MLE + 4 baselines <<<
│
├── baseline_gcl.py             # Baseline 1: Generative Cooperative Learning (GCL)
├── baseline_dast.py            # Baseline 2: DAST (ConvLSTM temporal predictor)
├── baseline_roadmap.py         # Baseline 3: ROADMAP (ConvGRU temporal predictor)
├── baseline_tmae.py            # Baseline 4: Temporal Masked Autoencoder (TMAE)
│
└── Funad_probe.py              # Baseline 5: FUN-AD (self-contained, own CLI entry point)
```

The codebase is organized as **two independent pipelines** that share the same
input `.pkl` data format:

| Pipeline | Files | Entry point |
|----------|-------|-------------|
| **Reconstruction-based** (MLE + GCL + DAST + ROADMAP + TMAE) | `mle_model.py`, `baseline_{gcl,dast,roadmap,tmae}.py`, `main.py` | `corridor.py` |
| **Feature-based** (FUN-AD) | `Funad_probe.py` | `Funad_probe.py` |

---

## 2. The five baselines

| # | Method | File | Family | Temporal? |
|---|--------|------|--------|-----------|
| 1 | **GCL** — Generative Cooperative Learning | `baseline_gcl.py` | Reconstruction (generator + discriminator) | No (single frame) |
| 2 | **DAST** | `baseline_dast.py` | Future-frame prediction (ConvLSTM) | Yes (window `T`) |
| 3 | **ROADMAP** | `baseline_roadmap.py` | Future-frame prediction (ConvGRU) | Yes (window `T`) |
| 4 | **TMAE** — Temporal Masked Autoencoder | `baseline_tmae.py` | Masked reconstruction (Transformer) | Yes (window `T`) |
| 5 | **FUN-AD** | `Funad_probe.py` | Feature-based (ResNet50 patch features + IRMB) | No (single frame) |

Baselines 1–4 are driven through `corridor.py`. FUN-AD (baseline 5) is run
through its own entry point because it operates on a different feature
representation (ResNet50 patch embeddings rather than raw frames).

---

## 3. Data format

All entry points consume a single pickle file. The pickle holds a dict keyed by
class name, where each value is a stack of frames:

```python
{
    "Normal":   ndarray (N_normal,  H, W, C),   # the clean / normal class
    "Fighting": ndarray (N_fight,   H, W, C),   # one array per anomaly class
    "Chasing":  ndarray (N_chase,   H, W, C),
    ...
}
```

A nested `{"data": {...}}` wrapper is also accepted (the loaders unwrap it
automatically). For each run, a `clean_key` (default `Normal`) is mixed with one
anomaly class to form an unlabeled training+evaluation set; the anomaly labels
are used only for computing AUC at evaluation time, never during training.

---

## 4. Usage

### 4.1 Reconstruction pipeline — MLE + GCL / DAST / ROADMAP / TMAE

```bash
python corridor.py \
    --pkl   /path/to/corridor.pkl \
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
|----------|---------|---------|
| `--pkl` | Path to the dataset pickle | *(required)* |
| `--anomalies` | One or more anomaly class names to evaluate | *(required)* |
| `--baselines` | Subset of `gcl dast roadmap tmae` to run | all four |
| `--resize_to` | Target `HxW` (both must be divisible by 8) | `280x480` |
| `--T` | Temporal window for dast/roadmap/tmae | `5` |
| `--batch_size` | Images per batch | `128` |

Results (per-anomaly, per-baseline PCC-AUC and MSE-AUC) are written to
`<outdir>/baseline_corridor_summary.json`.

> **Note on GPU memory.** The temporal baselines (DAST, ROADMAP, TMAE) consume
> roughly `T`× the memory of the single-frame ones because each sample is a
> `(T, C, H, W)` clip. On a 22 GB GPU at `280x480`, use a smaller
> `--batch_size` (e.g. `8`) for these, or reduce `--resize_to`.

### 4.2 Feature pipeline — FUN-AD

FUN-AD is run separately and uses the **same pickle**:

```bash
python Funad_probe.py \
    --pkl   /path/to/corridor.pkl \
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

FUN-AD extracts ResNet50 patch features, trains a small Local-Net with an
Iteratively-Reconstructed Memory Bank (IRMB), and rebuilds the memory bank at
**every training iteration** (the configuration faithful to the original FUN-AD
formulation). `--resize_to 224x224` matches the ResNet50 pretraining resolution.
Per-anomaly summaries are written to `<outdir>/all_configs_summary.{json,csv}`.

---

## 5. Scoring and AUC convention

For the reconstruction pipeline, every frame receives two reconstruction-quality
scores — Pearson correlation (PCC) and MSE between input and reconstruction. The
frame-level scores are compared against the anomaly labels with `roc_auc_score`,
and both `PCC-AUC` and `MSE-AUC` are reported per epoch. The best epoch is
selected automatically.

FUN-AD reports a sign-invariant image-level AUC from its patch-distance scores.

---

## 6. Notes / known limitations

- **MLE driver.** `main.aue_mle_recon` implements the proposed method, but it is
  currently invoked only through experiment scripts and is **not yet wired into
  the `corridor.py` CLI** (whose `--baselines` choices cover the four baselines).
  Run the MLE model via `main.aue_mle_recon` directly, or add an `mle` entry to
  `BASELINE_RUNNERS` in `corridor.py`.
- **Single GPU assumed.** All modules set `device = torch.device('cuda')`.
- **Dependencies.** `torch`, `torchvision`, `numpy`, `scikit-learn`,
  `audtorch`, `opencv-python`, `scipy`, `matplotlib`, `seaborn`, `tqdm`.
