# GANomaly on IITB-Corridor (Single-Frame UVAD Baseline)

This repository implements **GANomaly** (Akcay et al., 2018) as a single-frame
anomaly-detection baseline on a subset of the **IITB-Corridor** dataset.

GANomaly is a one-class (OCC) method: it trains only on *normal* frames and
scores anomalies by latent-vector reconstruction error. Unlike optical-flow or
temporal baselines, it needs neither flow nor temporal windows — each frame is
scored independently. All data is read from a single pickle.

---

## 1. Method

GANomaly's generator is an encoder–decoder–encoder stack:

```
x ──Ge──► z ──Gd──► x_hat ──E──► z_hat
```

- `Ge` encodes the input frame to a latent vector `z`.
- `Gd` decodes `z` to a reconstruction `x_hat`.
- `E` re-encodes `x_hat` to `z_hat`.
- **Anomaly score = ‖z − z_hat‖** (latent reconstruction error).

A DCGAN-style discriminator provides a feature-matching adversarial signal. The
network is built for 64×64 inputs.

Training loss (generator): `w_adv · feature_matching + w_con · L1(x, x_hat) + w_enc · L2(z, z_hat)`,
with the paper's defaults `w_adv=1, w_con=50, w_enc=1`. The discriminator uses
standard real/fake BCE.

---

## 2. Repository structure

```text
.
├── README.md
├── config.py          # All paths and hyperparameters
├── dataset.py         # Loads frames from the pkl; OCC train/test split
├── models.py          # GANomaly NetG (Ge/Gd/E) and NetD
├── train.py           # Training loop (normal frames only)
├── evaluate.py        # Scoring, overall + per-class AUC, writes scores.npz
└── auc_from_npz.py    # Recompute AUC offline from a saved scores.npz
```

---

## 3. Data format

A single pickle keyed by class name, each value a stack of `uint8` HWC frames:

```python
{
    "data": {
        "Normal":      ndarray (N_normal, H, W, 3),   # e.g. (10333, 216, 384, 3)
        "CarryObject": ndarray (n_c, H, W, 3),
        "Fighting":    ndarray (n_f, H, W, 3),
        ... one entry per anomaly class ...
    }
}
```

The ten anomaly classes are: `CarryObject, Fighting, Chasing, Hiding, Loitering,
Protest, PlayingWithBall, SuddenRunning, BagExchange, Cycling`. Labels come
directly from the class key (anomaly frames were pre-filtered via `.npy`
annotations, so the pkl labels are trusted).

**Split** (in `dataset.py`):

| Split | Content | Label |
|-------|---------|-------|
| Train | first `TRAIN_RATIO` (0.9) of `Normal` | normal only (OCC) |
| Test  | remaining `Normal` + **all** anomaly frames | 0 = normal, 1 = anomaly |

Test frames are concatenated as `[ held-out Normal ] + [ each anomaly class in
ANOMALY_CLASSES order ]`. This ordering is what enables per-class AUC.

---

## 4. Usage

Configure paths and hyperparameters in `config.py`, then:

```bash
# 1. Train (normal frames only)
python train.py

# 2. Evaluate: overall + per-class AUC, saves results/scores.npz
python evaluate.py

# 3. (optional) Recompute AUC offline from a saved npz
python auc_from_npz.py results/scores.npz
```

Key hyperparameters (`config.py`): `IMG_SIZE=64`, `NZ=100`, `EPOCHS=20`,
`BATCH_SIZE=64`, `LR=2e-4`, loss weights `W_ADV=1, W_CON=50, W_ENC=1`,
`SEED=42`.

---

## 5. Scoring and AUC convention

Each test frame gets one scalar score — the per-sample mean L1 latent error
`‖z − z_hat‖₁`. Scores are min-max normalized (a GANomaly convention; this does
not affect AUC) and compared against frame labels with `roc_auc_score`. Both a
**single overall frame-level ROC-AUC** and **per-class AUC** (each anomaly class
vs. the held-out Normal frames) are reported. `evaluate.py` also writes
`results/scores.npz` (`scores`, `labels`) for offline reanalysis.

---

## 6. Notes / things to adjust before reuse

- **Hardcoded absolute paths.** `config.py` points at cluster-specific paths
  (`/blue/iruchkin/...`). Update `PKL_PATH` and `WORK_DIR` for your environment
  before running.
- **`auc_from_npz.py` assumes exactly 1000 frames per anomaly class**
  (`PER_CLASS_N = 1000`) and falls back to overall-AUC-only if the counts don't
  match. `evaluate.py`, by contrast, splits per-class using each class's actual
  length from the pkl. If your subset isn't exactly 1000 frames/class, the
  per-class split in `auc_from_npz.py` will be skipped even though `evaluate.py`
  handles it correctly — prefer `evaluate.py`'s per-class numbers, or align the
  two scripts before relying on offline per-class AUC.
- **AUC definition.** This reports frame-level detection ROC-AUC, which is not
  directly comparable to latent-space separability AUC reported elsewhere in the
  broader project; state which is used in any comparison.

---

## 7. Reference

Akcay, S., Atapour-Abarghouei, A., & Breckon, T. P. (2018). *GANomaly:
Semi-Supervised Anomaly Detection via Adversarial Training.* ACCV 2018.
