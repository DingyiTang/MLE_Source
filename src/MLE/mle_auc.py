"""
Reconstruction-AUC Probe for MLE-UVAD on IITB Corridor
======================================================

Goal: close the loop on the latent-vs-reconstruction question.

Previous experiments (latent_probe_with_mle.py) showed how MLE reshapes the
LATENT geometry under different skip configurations. This script extends that
by also tracking RECONSTRUCTION-based anomaly scores (PCC and MSE) every
epoch, so you can directly see:

    latent geometry change (LDA AUC) --vs.-- downstream detectability (recon AUC)

The interesting comparison is:
    skip OFF + lam>0 :  MLE should compress latent AND downstream recon AUC
                        should improve (anomaly is forced to be reconstructed
                        as normal -> reconstruction error explodes).
    skip ON  + lam>0 :  MLE compresses latent, but the decoder bypasses the
                        latent via x_enc, so recon AUC should NOT improve.

Output for each (anomaly, skip, lambda) config:
    metrics_over_epochs.csv     -- all metrics per epoch
    metrics_curves.png          -- 4-panel diagnostic plot
                                   (latent vs recon AUC is the headline panel)
    score_histograms_final.png  -- clean/anomaly distribution of PCC and MSE
                                   at the final epoch
    score_histograms_best.png   -- same but at the epoch with the highest
                                   PCC AUC (the "best detection" snapshot)
    summary.json                -- best/worst epochs and AUCs

Usage
-----
# Single config:
python recon_auc_probe.py \
    --pkl /path/to/subset_images.pkl \
    --anomaly Fighting \
    --lambdas 1.0 \
    --skip_options off \
    --epochs 30

# Sweep:
python recon_auc_probe.py \
    --pkl /path/to/subset_images.pkl \
    --anomalies Fighting Chasing PlayingWithBall \
    --lambdas 0.0 0.1 1.0 \
    --skip_options on off \
    --epochs 30
"""

import argparse
import csv
import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset


# ----------------------------------------------------------------------
# Model (identical conventions to latent_probe_with_mle.py)
# ----------------------------------------------------------------------

class ProbeCAE(nn.Module):
    """CAE with optional decoder skip. H and W must be divisible by 8."""
    def __init__(self, latent_dim=32, in_channels=3, height=144, width=256,
                 with_skip=True):
        super().__init__()
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"height={height} and width={width} must both be divisible by 8.")
        self.with_skip = with_skip
        self.enc_h = height // 8
        self.enc_w = width // 8
        self.enc_flat = 32 * self.enc_h * self.enc_w

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, stride=2, padding=1),
            nn.BatchNorm2d(8), nn.ReLU(True),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(True),
        )
        self.encoder_fc = nn.Sequential(
            nn.Linear(self.enc_flat, 1024), nn.ReLU(True),
            nn.Linear(1024, 512), nn.ReLU(True),
            nn.Linear(512, latent_dim),
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 512), nn.ReLU(True),
            nn.Linear(512, 1024), nn.ReLU(True),
            nn.Linear(1024, self.enc_flat), nn.ReLU(True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(16), nn.ReLU(True),
            nn.ConvTranspose2d(16, 8, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(8), nn.ReLU(True),
            nn.ConvTranspose2d(8, in_channels, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x_enc = self.encoder(x)
        z = self.encoder_fc(x_enc.flatten(1))
        h = self.decoder_fc(z).view(x.size(0), 32, self.enc_h, self.enc_w)
        if self.with_skip:
            h = h + x_enc
        x_hat = self.decoder(h)
        return x_hat, z


class MLELoss(nn.Module):
    def __init__(self, sigma=0.1):
        super().__init__()
        self.sigma = sigma

    def forward(self, z):
        B = z.size(0)
        if B < 2:
            return torch.tensor(0.0, device=z.device, requires_grad=True)
        d = torch.cdist(z, z)
        i, j = torch.triu_indices(B, B, offset=1)
        gauss = torch.exp(-(d[i, j] ** 2) / (4 * self.sigma ** 2))
        V = torch.clamp(gauss.mean(), min=1e-8)
        return -torch.log(V)


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

class MixedDataset(Dataset):
    def __init__(self, clean, anomaly):
        self.images = np.concatenate([clean, anomaly], axis=0)
        self.labels = np.concatenate([
            np.zeros(len(clean), dtype=np.int64),
            np.ones(len(anomaly), dtype=np.int64),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(np.float32)
            if img.max() > 1.0:
                img = img / 255.0
        x = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        return x, int(self.labels[idx])


def resize_stack(arr, target_h, target_w):
    import cv2
    n, h, w, c = arr.shape
    if h == target_h and w == target_w:
        return arr
    out = np.empty((n, target_h, target_w, c), dtype=arr.dtype)
    for i in range(n):
        out[i] = cv2.resize(arr[i], (target_w, target_h), interpolation=cv2.INTER_AREA)
    return out


# ----------------------------------------------------------------------
# Scoring functions
# ----------------------------------------------------------------------

def pcc_batch(x, x_hat, eps=1e-8):
    """Per-sample Pearson correlation between x and x_hat. Higher = more
    similar; for anomaly detection we use -PCC as the score (so larger =
    more anomalous, consistent with MSE)."""
    x = x.flatten(1)
    xh = x_hat.flatten(1)
    x = x - x.mean(dim=1, keepdim=True)
    xh = xh - xh.mean(dim=1, keepdim=True)
    num = (x * xh).sum(dim=1)
    den = torch.sqrt((x.pow(2).sum(dim=1) * xh.pow(2).sum(dim=1)).clamp_min(eps))
    return num / den


@torch.no_grad()
def encode_recon_score(model, dataset, device, batch_size):
    """One sweep over the dataset that returns:
        z       : (N, D)   latent vectors
        y       : (N,)     labels (0=clean, 1=anomaly)
        pcc     : (N,)     per-sample PCC(x, x_hat)
        mse     : (N,)     per-sample MSE(x, x_hat)
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=(device.type == 'cuda'))
    model.eval()
    zs, ys, pccs, mses = [], [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        x_hat, z = model(x)
        p = pcc_batch(x, x_hat)
        m = ((x_hat - x) ** 2).mean(dim=(1, 2, 3))
        zs.append(z.cpu().numpy())
        pccs.append(p.cpu().numpy())
        mses.append(m.cpu().numpy())
        ys.append(y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y))
    return (np.concatenate(zs), np.concatenate(ys),
            np.concatenate(pccs), np.concatenate(mses))


def sign_invariant_auc(y, score):
    """AUC, but flipped if it's < 0.5 (we only care about separability)."""
    if len(np.unique(y)) < 2:
        return float('nan')
    a = roc_auc_score(y, score)
    return float(max(a, 1.0 - a))


def lda_auc_from_latent(z, y):
    """Linear discriminant AUC in latent space, sign-invariant."""
    z0 = z[y == 0]; z1 = z[y == 1]
    if len(z0) < 2 or len(z1) < 2:
        return float('nan')
    mu0 = z0.mean(axis=0); mu1 = z1.mean(axis=0)
    cov = ((z0 - mu0).T @ (z0 - mu0) + (z1 - mu1).T @ (z1 - mu1)) / (len(z0) + len(z1) - 2)
    cov += np.eye(cov.shape[0]) * 1e-4
    w = np.linalg.solve(cov, mu1 - mu0)
    scores = z @ w
    return sign_invariant_auc(y, scores)


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------

def plot_metrics_curves(metrics_log, save_path, config_tag):
    """The headline plot. 4 panels:
        (a) loss components
        (b) LATENT AUC vs RECON AUC (PCC and MSE)  <-- key panel
        (c) PCC gap (mean clean PCC - mean anomaly PCC)
        (d) latent std
    """
    epochs = [m['epoch'] for m in metrics_log]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    ax = axes[0, 0]
    ax.plot(epochs, [m['loss_mse'] for m in metrics_log], 'o-', label='MSE')
    ax.plot(epochs, [m['loss_mle'] for m in metrics_log], 's-', label='MLE')
    ax.set_xlabel('epoch'); ax.set_ylabel('loss (log)')
    ax.set_yscale('log')
    ax.set_title('Training losses')
    ax.legend(); ax.grid(True, alpha=0.3)

    # The headline: latent vs recon detectability.
    ax = axes[0, 1]
    ax.plot(epochs, [m['lda_auc'] for m in metrics_log], 'o-',
            color='tab:green', label='LDA AUC (latent)')
    ax.plot(epochs, [m['pcc_auc'] for m in metrics_log], 's-',
            color='tab:red', label='PCC AUC (recon)')
    ax.plot(epochs, [m['mse_auc'] for m in metrics_log], '^-',
            color='tab:orange', label='MSE AUC (recon)')
    ax.axhline(0.5, color='gray', ls='--', lw=0.8)
    ax.set_xlabel('epoch'); ax.set_ylabel('AUC')
    ax.set_ylim(0.45, 1.02)
    ax.set_title('Latent separability vs reconstruction-based detectability\n'
                 '(if MLE works as intended: LDA drops, recon AUC rises)')
    ax.legend(loc='lower left'); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(epochs, [m['pcc_mean_clean'] for m in metrics_log], 'o-',
            color='tab:blue', label='mean PCC(clean)')
    ax.plot(epochs, [m['pcc_mean_anomaly'] for m in metrics_log], 's-',
            color='tab:orange', label='mean PCC(anomaly)')
    ax.set_xlabel('epoch'); ax.set_ylabel('PCC')
    ax.set_title('Reconstruction PCC: clean vs anomaly\n'
                 '(gap widening = anomaly being reconstructed worse than clean)')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(epochs, [m['latent_std'] for m in metrics_log], 'o-', color='tab:purple')
    ax.set_xlabel('epoch'); ax.set_ylabel('latent std')
    ax.set_title('Latent scale (MLE compression indicator)')
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"Recon-AUC probe  |  {config_tag}", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_score_histograms(pcc, mse, y, save_path, title_suffix=''):
    """Two side-by-side histograms: PCC and MSE distributions for clean vs anomaly."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    ax = axes[0]
    ax.hist(pcc[y == 0], bins=50, alpha=0.6, label=f'clean (n={(y==0).sum()})',
            color='tab:blue', density=True)
    ax.hist(pcc[y == 1], bins=50, alpha=0.6, label=f'anomaly (n={(y==1).sum()})',
            color='tab:orange', density=True)
    ax.set_xlabel('PCC(x, x_hat)'); ax.set_ylabel('density')
    ax.set_title(f'PCC distribution {title_suffix}')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    # MSE distribution; log scale on x sometimes helps when one tail is heavy.
    ax.hist(mse[y == 0], bins=50, alpha=0.6, label=f'clean (n={(y==0).sum()})',
            color='tab:blue', density=True)
    ax.hist(mse[y == 1], bins=50, alpha=0.6, label=f'anomaly (n={(y==1).sum()})',
            color='tab:orange', density=True)
    ax.set_xlabel('MSE(x, x_hat)'); ax.set_ylabel('density')
    ax.set_title(f'MSE distribution {title_suffix}')
    ax.legend(); ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# One config = one full training run
# ----------------------------------------------------------------------

@dataclass
class ConfigResult:
    anomaly: str
    with_skip: bool
    mle_lambda: float
    n_epochs: int
    config_tag: str
    outdir: str
    # Best PCC AUC and at what epoch
    best_pcc_epoch: int
    best_pcc_auc: float
    # Best MSE AUC and at what epoch
    best_mse_epoch: int
    best_mse_auc: float
    # Max gap between mean PCC of clean and mean PCC of anomaly
    # (largest separation between class centroids in PCC space).
    max_pcc_gap_epoch: int
    max_pcc_gap: float
    max_pcc_gap_pcc_auc: float
    max_pcc_gap_mse_auc: float
    # Final-epoch values
    final_lda_auc: float
    final_pcc_auc: float
    final_mse_auc: float
    final_latent_std: float
    final_pcc_mean_clean: float
    final_pcc_mean_anomaly: float


def run_one_config(anomaly: str, clean_arr: np.ndarray, anom_arr: np.ndarray,
                   with_skip: bool, mle_lambda: float, args, device,
                   outdir_root: Path) -> ConfigResult:
    config_tag = f"{anomaly}_skip{'On' if with_skip else 'Off'}_lam{mle_lambda:g}"
    outdir = outdir_root / config_tag
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"\n=========================================")
    print(f"  CONFIG: {config_tag}")
    print(f"=========================================")
    print(f"  clean: {clean_arr.shape}, anomaly: {anom_arr.shape}")

    dataset = MixedDataset(clean_arr, anom_arr)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=(device.type == 'cuda'))

    h, w, c = clean_arr.shape[1], clean_arr.shape[2], clean_arr.shape[3]
    model = ProbeCAE(latent_dim=args.latent_dim, in_channels=c,
                     height=h, width=w, with_skip=with_skip).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    mle_criterion = MLELoss(sigma=args.mle_sigma).to(device) if mle_lambda > 0 else None

    metrics_log = []
    # Cache the per-sample scores at best and final epochs so we can plot histograms.
    best_pcc_auc = -1.0; best_pcc_epoch = -1; best_pcc_snapshot = None
    best_mse_auc = -1.0; best_mse_epoch = -1
    # Also track the epoch where mean(PCC_clean) - mean(PCC_anomaly) is largest.
    # This is "max separation between class centroids" -- not the same thing as
    # max AUC (AUC is about ranking, gap is about means).
    max_pcc_gap = -np.inf; max_pcc_gap_epoch = -1
    max_pcc_gap_snapshot = None
    max_pcc_gap_pcc_auc = float('nan'); max_pcc_gap_mse_auc = float('nan')
    final_snapshot = None

    for ep in range(1, args.epochs + 1):
        # -------- train one epoch --------
        model.train()
        sum_mse_loss = 0.0; sum_mle_loss = 0.0; n_seen = 0
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            x_hat, z = model(x)
            loss_mse = F.mse_loss(x_hat, x)
            if mle_lambda > 0:
                loss_mle = mle_criterion(z)
                total = loss_mse + mle_lambda * loss_mle
            else:
                loss_mle = torch.tensor(0.0, device=device)
                total = loss_mse
            total.backward()
            opt.step()
            bs = x.size(0)
            sum_mse_loss += loss_mse.item() * bs
            sum_mle_loss += loss_mle.item() * bs
            n_seen += bs

        # -------- evaluate latent + recon scores --------
        z, y, pcc, mse = encode_recon_score(model, dataset, device, args.batch_size)
        lda = lda_auc_from_latent(z, y)
        # For anomaly detection: anomaly should have LOWER PCC and HIGHER MSE.
        # We use sign-invariant AUC so direction doesn't matter; we want to
        # measure separability, not assume the sign.
        pcc_auc = sign_invariant_auc(y, -pcc)   # -PCC as "anomaly score"
        mse_auc = sign_invariant_auc(y, mse)
        latent_std = float(z.std())
        pcc_mean_clean = float(pcc[y == 0].mean())
        pcc_mean_anomaly = float(pcc[y == 1].mean())
        mse_mean_clean = float(mse[y == 0].mean())
        mse_mean_anomaly = float(mse[y == 1].mean())

        row = {
            'epoch': ep,
            'loss_mse': sum_mse_loss / n_seen,
            'loss_mle': sum_mle_loss / n_seen,
            'lda_auc': lda,
            'pcc_auc': pcc_auc,
            'mse_auc': mse_auc,
            'latent_std': latent_std,
            'pcc_mean_clean': pcc_mean_clean,
            'pcc_mean_anomaly': pcc_mean_anomaly,
            'pcc_gap': pcc_mean_clean - pcc_mean_anomaly,
            'mse_mean_clean': mse_mean_clean,
            'mse_mean_anomaly': mse_mean_anomaly,
            'mse_gap': mse_mean_anomaly - mse_mean_clean,
        }
        metrics_log.append(row)

        if pcc_auc > best_pcc_auc:
            best_pcc_auc = pcc_auc
            best_pcc_epoch = ep
            best_pcc_snapshot = (pcc.copy(), mse.copy(), y.copy())
        if mse_auc > best_mse_auc:
            best_mse_auc = mse_auc
            best_mse_epoch = ep
        # Note: row['pcc_gap'] = pcc_mean_clean - pcc_mean_anomaly. If anomaly
        # is reconstructed *worse* than clean (the expected pattern), this is
        # positive and larger = more separated. We track its maximum.
        if row['pcc_gap'] > max_pcc_gap:
            max_pcc_gap = row['pcc_gap']
            max_pcc_gap_epoch = ep
            max_pcc_gap_snapshot = (pcc.copy(), mse.copy(), y.copy())
            max_pcc_gap_pcc_auc = pcc_auc
            max_pcc_gap_mse_auc = mse_auc
        final_snapshot = (pcc.copy(), mse.copy(), y.copy())

        if ep == 1 or ep % args.log_every == 0 or ep == args.epochs:
            print(f"    ep {ep:3d}/{args.epochs}  "
                  f"mse_loss={row['loss_mse']:.5f}  mle_loss={row['loss_mle']:.5f}  "
                  f"LDA={lda:.3f}  PCC-AUC={pcc_auc:.3f}  MSE-AUC={mse_auc:.3f}  "
                  f"z_std={latent_std:.4f}")

    # -------- save CSV --------
    with open(outdir / 'metrics_over_epochs.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_log[0].keys()))
        writer.writeheader()
        for m in metrics_log:
            writer.writerow(m)

    # -------- plot curves --------
    plot_metrics_curves(metrics_log, outdir / 'metrics_curves.png', config_tag)

    # -------- histograms at best PCC epoch and at final epoch --------
    if best_pcc_snapshot is not None:
        pcc_b, mse_b, y_b = best_pcc_snapshot
        plot_score_histograms(
            pcc_b, mse_b, y_b,
            outdir / 'score_histograms_best.png',
            title_suffix=f'(best PCC-AUC epoch {best_pcc_epoch}: '
                         f'PCC-AUC={best_pcc_auc:.3f})')

    if max_pcc_gap_snapshot is not None:
        pcc_g, mse_g, y_g = max_pcc_gap_snapshot
        plot_score_histograms(
            pcc_g, mse_g, y_g,
            outdir / 'score_histograms_max_pcc_gap.png',
            title_suffix=f'(max PCC-gap epoch {max_pcc_gap_epoch}: '
                         f'gap={max_pcc_gap:.4f}, PCC-AUC={max_pcc_gap_pcc_auc:.3f})')
        # Save raw scores for this snapshot too, since it is a distinct point of interest.
        np.savez_compressed(outdir / 'max_pcc_gap_scores.npz',
                            pcc=pcc_g, mse=mse_g, y=y_g,
                            epoch=max_pcc_gap_epoch, gap=max_pcc_gap)

    if final_snapshot is not None:
        pcc_f, mse_f, y_f = final_snapshot
        final_pcc_auc = metrics_log[-1]['pcc_auc']
        final_mse_auc = metrics_log[-1]['mse_auc']
        plot_score_histograms(
            pcc_f, mse_f, y_f,
            outdir / 'score_histograms_final.png',
            title_suffix=f'(final epoch {args.epochs}: '
                         f'PCC-AUC={final_pcc_auc:.3f}, MSE-AUC={final_mse_auc:.3f})')
        # Also save raw scores for any downstream analysis.
        np.savez_compressed(outdir / 'final_scores.npz',
                            pcc=pcc_f, mse=mse_f, y=y_f)

    # -------- build result dataclass --------
    final = metrics_log[-1]
    result = ConfigResult(
        anomaly=anomaly,
        with_skip=with_skip,
        mle_lambda=mle_lambda,
        n_epochs=args.epochs,
        config_tag=config_tag,
        outdir=str(outdir),
        best_pcc_epoch=best_pcc_epoch,
        best_pcc_auc=best_pcc_auc,
        best_mse_epoch=best_mse_epoch,
        best_mse_auc=best_mse_auc,
        max_pcc_gap_epoch=max_pcc_gap_epoch,
        max_pcc_gap=float(max_pcc_gap) if max_pcc_gap > -np.inf else float('nan'),
        max_pcc_gap_pcc_auc=float(max_pcc_gap_pcc_auc),
        max_pcc_gap_mse_auc=float(max_pcc_gap_mse_auc),
        final_lda_auc=final['lda_auc'],
        final_pcc_auc=final['pcc_auc'],
        final_mse_auc=final['mse_auc'],
        final_latent_std=final['latent_std'],
        final_pcc_mean_clean=final['pcc_mean_clean'],
        final_pcc_mean_anomaly=final['pcc_mean_anomaly'],
    )

    with open(outdir / 'summary.json', 'w') as f:
        json.dump(asdict(result), f, indent=2)

    print(f"\n  Best PCC-AUC: {best_pcc_auc:.4f} at epoch {best_pcc_epoch}")
    print(f"  Best MSE-AUC: {best_mse_auc:.4f} at epoch {best_mse_epoch}")
    print(f"  Max PCC-gap : {max_pcc_gap:.4f} at epoch {max_pcc_gap_epoch} "
          f"(PCC-AUC={max_pcc_gap_pcc_auc:.4f}, MSE-AUC={max_pcc_gap_mse_auc:.4f})")
    print(f"  Final  PCC-AUC: {final['pcc_auc']:.4f}  MSE-AUC: {final['mse_auc']:.4f}  "
          f"LDA-AUC: {final['lda_auc']:.4f}")
    return result


# ----------------------------------------------------------------------
# Argument helpers
# ----------------------------------------------------------------------

def parse_skip_options(opts: List[str]) -> List[bool]:
    out = []
    for o in opts:
        s = o.strip().lower()
        if s in ('on', 'true', '1', 'yes'):
            out.append(True)
        elif s in ('off', 'false', '0', 'no'):
            out.append(False)
        else:
            raise ValueError(f"Unknown skip option: '{o}'. Use 'on' or 'off'.")
    return out


def parse_resize(resize_str: str) -> Tuple[int, int]:
    s = resize_str.lower().replace('*', 'x').replace(',', 'x')
    parts = s.split('x')
    if len(parts) != 2:
        raise ValueError(f"--resize_to must be 'HxW' (e.g. '144x256'), got '{resize_str}'")
    h, w = int(parts[0]), int(parts[1])
    if h % 8 != 0 or w % 8 != 0:
        raise ValueError(f"--resize_to H={h} W={w}: both must be divisible by 8.")
    return h, w


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pkl', type=str, required=True)
    p.add_argument('--anomalies', nargs='+', required=True,
                   help="Anomaly class keys in data['data'] "
                        "(e.g. Fighting Chasing PlayingWithBall)")
    p.add_argument('--clean_key', type=str, default='Normal')
    p.add_argument('--lambdas', nargs='+', type=float, default=[0.0, 1.0],
                   help='MLE weights to test. 0.0 = vanilla AE baseline.')
    p.add_argument('--skip_options', nargs='+', default=['on', 'off'],
                   help="'on' / 'off'. Pass both to compare.")
    p.add_argument('--clean_count', type=int, default=5000)
    p.add_argument('--anomaly_count', type=int, default=500)
    p.add_argument('--resize_to', type=str, default='144x256')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--latent_dim', type=int, default=32)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--mle_sigma', type=float, default=0.1)
    p.add_argument('--log_every', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', type=str, default='recon_auc_probe')
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    target_h, target_w = parse_resize(args.resize_to)
    skip_bools = parse_skip_options(args.skip_options)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.pkl}")
    with open(args.pkl, 'rb') as f:
        raw = pickle.load(f)
    if 'data' in raw and isinstance(raw['data'], dict):
        data = raw['data']
    else:
        data = raw

    if args.clean_key not in data:
        raise KeyError(f"clean key '{args.clean_key}' not found. "
                       f"Available: {sorted(data.keys())}")

    n_c = min(args.clean_count, len(data[args.clean_key]))
    clean_arr = resize_stack(data[args.clean_key][:n_c], target_h, target_w)
    print(f"  clean '{args.clean_key}' (resized {target_h}x{target_w}): {clean_arr.shape}")

    n_total = len(args.anomalies) * len(skip_bools) * len(args.lambdas)
    print(f"\nWill run {n_total} configuration(s):")
    print(f"  anomalies = {args.anomalies}")
    print(f"  skip      = {skip_bools}")
    print(f"  lambdas   = {args.lambdas}")
    print(f"  epochs    = {args.epochs}")
    print(f"  resize    = {target_h}x{target_w}")

    all_results = []
    run_i = 0
    for anomaly in args.anomalies:
        if anomaly not in data:
            print(f"\n[warn] '{anomaly}' not in pkl; skipping. "
                  f"Available: {sorted(data.keys())}")
            continue
        n_a = min(args.anomaly_count, len(data[anomaly]))
        anom_arr = resize_stack(data[anomaly][:n_a], target_h, target_w)

        for with_skip in skip_bools:
            for lam in args.lambdas:
                run_i += 1
                print(f"\n[{run_i}/{n_total}] starting config...")
                r = run_one_config(anomaly, clean_arr, anom_arr,
                                   with_skip, lam, args, device, outdir)
                all_results.append(r)

    if all_results:
        with open(outdir / 'all_configs_summary.json', 'w') as f:
            json.dump([asdict(r) for r in all_results], f, indent=2)
        with open(outdir / 'all_configs_summary.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(all_results[0]).keys()))
            writer.writeheader()
            for r in all_results:
                writer.writerow(asdict(r))

    print("\n" + "=" * 105)
    print("ALL CONFIGS SUMMARY  (the headline question: how does each AUC compare?)")
    print("=" * 105)
    print(f"{'config':<48} {'LDA':>7} {'PCC-AUC':>9} {'MSE-AUC':>9} "
          f"{'best-PCC':>9} {'best-MSE':>9} {'z_std':>8}")
    print("-" * 105)
    for r in all_results:
        print(f"{r.config_tag:<48} {r.final_lda_auc:>7.3f} {r.final_pcc_auc:>9.3f} "
              f"{r.final_mse_auc:>9.3f} {r.best_pcc_auc:>9.3f} {r.best_mse_auc:>9.3f} "
              f"{r.final_latent_std:>8.4f}")

    print("\nHow to read this:")
    print("  PCC-AUC and MSE-AUC are the headline 'downstream anomaly detectability' numbers.")
    print("  LDA-AUC is the 'latent linear separability' (kept for comparison).")
    print("  Hypothesis: skipOff + lam>0 should LIFT recon AUCs (MLE forces normal-style")
    print("  recon for anomalies). skipOn + lam>0 should NOT lift recon AUCs (skip bypasses")
    print("  the MLE-compressed latent), even though LDA drops.")
    print(f"\nAll outputs in: {outdir.resolve()}")


if __name__ == '__main__':
    main()