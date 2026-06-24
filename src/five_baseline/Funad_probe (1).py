"""
FUN-AD on IITB Corridor
=======================

Implementation of FUN-AD (WACV 2025) adapted to your IITB Corridor pkl format.

Method summary (paper Sec. 4):
  - Backbone E: pretrained ResNet50 (frozen). Patch features are taken from
    intermediate layers (we follow PatchCore/SimpleNet convention: layer2 +
    layer3, upsampled to a common spatial grid, channel-concatenated).
  - Local-Net phi: a small MLP that maps an adapted patch feature -> anomaly
    probability in [0,1]. It has a learnable feature adaptor (phi_adaptor)
    and a classifier head (phi_classifier).
  - Iteratively Reconstructed Memory Bank (IRMB):
      For each training iteration, build a memory bank of patch features taken
      ONLY from images whose current global anomaly score (max over patches)
      falls below threshold tau_b after min-max normalization across the batch.
  - Pseudo-labels:
      For each patch in the mini-batch, find the nearest neighbor in the memory
      bank (excluding itself), min-max normalize the distances within the batch
      to get s_ij, then assign hard label y_ij = 1 if s_ij > tau_n else 0.
  - Mutual smoothness loss:
      Find mutually closest patch pairs inside the mini-batch (paper Eq. 10),
      L1-align their predicted anomaly scores. Reduces ill-posed pseudo-labels.
  - Ambiguous-feature augmentation:
      Patches whose s_ij is between tau_n and tau_c get additive Gaussian noise
      (covariance estimated from batch feature variance per dim).
  - Image-level inference: spatial max-pool of phi(patch).

Per-anomaly run (same convention as latent_probe_with_mle.py and
recon_auc_probe.py): 1 model per (anomaly) class. The training set mixes
clean + anomaly samples, all unlabeled, which is exactly the fully-unsupervised
setting FUN-AD is designed for.

Outputs per config:
  metrics_over_epochs.csv     -- image AUC, losses per epoch
  final_scores.npz            -- per-image anomaly score + y (for downstream
                                 plotting with plot_pcc_scatters.py if desired)
  summary.json                -- best/final AUC + config info
  metrics_curves.png          -- AUC and loss curves

Usage
-----
python funad_probe.py \\
    --pkl /path/to/subset_images.pkl \\
    --anomalies CarryObject Fighting Chasing Hiding Loitering Protest \\
                PlayingWithBall SuddenRunning BagExchange \\
    --epochs 30
"""

import argparse
import csv
import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models


# ----------------------------------------------------------------------
# Dataset (same convention as your other probes)
# ----------------------------------------------------------------------

# ImageNet normalization stats (required for the pretrained ResNet50).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class MixedDataset(Dataset):
    """Concatenates clean and anomaly arrays. Returns (img_tensor, label)."""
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
        # ImageNet normalize (in HWC, then transpose).
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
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
# Backbone: frozen ResNet50, returns concatenated patch features
# ----------------------------------------------------------------------

class ResNet50PatchExtractor(nn.Module):
    """Extract patch-level features from ResNet50 by hooking layer2 and layer3,
    bilinearly resizing layer3 to layer2's spatial size, and concatenating
    along channels. The output has shape (B, C2+C3, H2, W2)."""

    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # We'll forward up to layer3 manually to grab both feature maps.
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        # Freeze everything; we only use it as a feature extractor.
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        # We expose the output channel count for downstream layers.
        # ResNet50 layer2 = 512 channels, layer3 = 1024 channels.
        self.feature_channels = 512 + 1024

    def train(self, mode=True):
        # Keep BN in eval mode regardless of outer .train()/.eval() calls,
        # because the backbone is frozen.
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.bn1(h)
        h = self.relu(h)
        h = self.maxpool(h)
        h = self.layer1(h)
        f2 = self.layer2(h)
        f3 = self.layer3(f2)
        # Bring layer3 up to layer2's spatial resolution and concat on channels.
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat([f2, f3_up], dim=1)  # (B, 1536, H, W)


# ----------------------------------------------------------------------
# Local-Net: feature adaptor + classifier
# ----------------------------------------------------------------------

class LocalNet(nn.Module):
    """phi(f) = phi_classifier(phi_adaptor(f)).

    phi_adaptor: shared adapted-feature space used by IRMB and pseudo-label
                 distance computation (paper Eq. 7).
    phi_classifier: produces the per-patch anomaly probability used by L_phi
                    and L_MS (paper Eq. 9, Eq. 11).
    """
    def __init__(self, in_dim: int, adapted_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.adaptor = nn.Sequential(
            nn.Linear(in_dim, adapted_dim),
            nn.GELU(),
            nn.Linear(adapted_dim, adapted_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(adapted_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def adapt(self, f: torch.Tensor) -> torch.Tensor:
        return self.adaptor(f)

    def score(self, f_adapted: torch.Tensor) -> torch.Tensor:
        """Sigmoid'd anomaly probability in [0,1]."""
        return torch.sigmoid(self.classifier(f_adapted)).squeeze(-1)

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = self.adapt(f)
        s = self.score(a)
        return s, a


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def min_max_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    lo = x.min()
    hi = x.max()
    return (x - lo) / (hi - lo + eps)


@torch.no_grad()
def extract_patch_features(extractor: ResNet50PatchExtractor,
                           loader: DataLoader,
                           device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """Run all images through the frozen backbone once and cache patch features.

    Returns:
        feats : (N, P, C) -- per-image patch features
        labels: (N,)
        (H, W): spatial size of the patch grid
    """
    feats_chunks, labels_chunks = [], []
    grid_hw = None
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        f = extractor(x)  # (B, C, H, W)
        if grid_hw is None:
            grid_hw = (f.shape[2], f.shape[3])
        B, C, H, W = f.shape
        f = f.permute(0, 2, 3, 1).reshape(B, H * W, C).contiguous()
        feats_chunks.append(f.cpu())
        labels_chunks.append(y if isinstance(y, torch.Tensor) else torch.tensor(y))
    feats = torch.cat(feats_chunks, dim=0)
    labels = torch.cat(labels_chunks, dim=0)
    return feats, labels, grid_hw


@torch.no_grad()
def compute_image_scores(local_net: LocalNet,
                         feats: torch.Tensor,
                         device: torch.device,
                         batch_size: int = 32) -> np.ndarray:
    """Per-image score = max over patches of phi(f_ij). Pure inference path."""
    local_net.eval()
    scores = []
    N = feats.shape[0]
    for i in range(0, N, batch_size):
        chunk = feats[i:i + batch_size].to(device)
        B, P, C = chunk.shape
        s, _ = local_net(chunk.view(B * P, C))
        s = s.view(B, P)
        img_score = s.max(dim=1).values
        scores.append(img_score.cpu().numpy())
    return np.concatenate(scores, axis=0)


def sign_invariant_auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float('nan')
    a = roc_auc_score(y, score)
    return float(max(a, 1.0 - a))


# ----------------------------------------------------------------------
# Training inner loop -- one iteration on one mini-batch
# ----------------------------------------------------------------------

def train_one_iter(local_net: LocalNet,
                   batch_feats: torch.Tensor,   # (B, P, C) raw patch features (on device)
                   all_feats: torch.Tensor,     # (N, P, C) for IRMB construction (on device or cpu)
                   optimizer: torch.optim.Optimizer,
                   tau_b: float, tau_n: float, tau_c: float,
                   mle_lambda_ms: float,
                   memory_bank_size: int,
                   device: torch.device,
                   global_step: int) -> dict:
    """One training step: IRMB build -> pseudo-label -> loss -> step.

    Notation in this function follows paper Sec. 4.1-4.3:
      tau_b : threshold on image-level normalized score for IRMB membership.
      tau_n : threshold on patch-level normalized distance to call "anomaly".
      tau_c : "confident anomaly" threshold; patches with s in (tau_n, tau_c)
              are ambiguous and get Gaussian noise augmentation.
    """
    local_net.train()
    B, P, C = batch_feats.shape

    # ---------- Step 1: Iteratively Reconstructed Memory Bank ----------
    # Score every training image with the current phi, then build a memory
    # bank from patches of low-scoring (likely-normal) images.
    with torch.no_grad():
        N = all_feats.shape[0]
        # Compute max-pooled image scores for all training images, batched
        # to avoid blowing up memory. all_feats is kept on CPU; we move it
        # in chunks.
        all_img_scores = torch.empty(N, device=device)
        chunk = 64
        for i in range(0, N, chunk):
            f = all_feats[i:i + chunk].to(device, non_blocking=True)
            b = f.shape[0]
            s, _ = local_net(f.view(b * P, C))
            s = s.view(b, P).max(dim=1).values
            all_img_scores[i:i + b] = s

        # Min-max normalize (paper Eq. 6) and threshold with tau_b.
        s_norm = min_max_normalize(all_img_scores)
        normal_mask = s_norm < tau_b
        normal_indices = torch.nonzero(normal_mask, as_tuple=False).flatten()
        if normal_indices.numel() == 0:
            # Pathological case (e.g. all scores tied at the start). Fall back
            # to taking the lowest-scoring 25% of images.
            k = max(1, N // 4)
            _, normal_indices = torch.topk(-all_img_scores, k=k)

        # Subsample images then patches to cap memory bank size.
        n_imgs_for_bank = min(normal_indices.numel(),
                              max(1, memory_bank_size // P))
        perm = torch.randperm(normal_indices.numel(), device=device)
        chosen_img_idx = normal_indices[perm[:n_imgs_for_bank]].cpu()

        bank_raw = all_feats[chosen_img_idx].to(device)  # (n_imgs, P, C)
        bank_raw = bank_raw.view(-1, C)                  # (n_imgs*P, C)
        # Adapt the bank features through phi^adaptor (paper Sec. 4.1).
        # We compute under no_grad to avoid backprop through the bank.
        bank = local_net.adapt(bank_raw)                  # (M, D)

    # ---------- Step 2: Pseudo-label assignment ----------
    # Adapt the batch features. We need gradients to flow through phi later.
    batch_flat = batch_feats.view(B * P, C)
    batch_adapt = local_net.adapt(batch_flat)             # (BP, D)

    with torch.no_grad():
        # Distance from each batch feature to every bank feature.
        # cdist returns (BP, M). For very large BP and M this can be heavy,
        # so we chunk it.
        BP = batch_adapt.shape[0]
        M = bank.shape[0]
        chunk_q = 4096
        min_dists = torch.empty(BP, device=device)
        for i in range(0, BP, chunk_q):
            d = torch.cdist(batch_adapt[i:i + chunk_q].detach(), bank)
            # Exclude exact-zero distances (self matches if any patch made
            # it into the bank via being labeled normal earlier).
            d = d.masked_fill(d <= 1e-9, float('inf'))
            min_dists[i:i + chunk_q] = d.min(dim=1).values
        # Min-max normalize within the mini-batch (paper Eq. 8).
        s_pseudo = min_max_normalize(min_dists)
        y_pseudo = (s_pseudo > tau_n).float()             # hard label

        # Ambiguous-feature mask: tau_n < s < tau_c. We'll add Gaussian noise
        # to these in the *raw* feature space, then re-adapt and re-predict.
        ambig_mask = (s_pseudo > tau_n) & (s_pseudo < tau_c)

    # ---------- Step 3: Ambiguous-feature Gaussian augmentation ----------
    # The paper estimates per-dim variance of patch features within the batch
    # and adds N(0, diag(Lambda)) noise to ambiguous patches.
    if ambig_mask.any():
        with torch.no_grad():
            # Std per channel across the entire mini-batch.
            sigma_per_dim = batch_flat.std(dim=0, keepdim=True) + 1e-6
            noise = torch.randn_like(batch_flat) * sigma_per_dim
        batch_flat_aug = torch.where(
            ambig_mask.unsqueeze(-1),
            batch_flat + noise,
            batch_flat,
        )
        batch_adapt_aug = local_net.adapt(batch_flat_aug)
        s_pred = local_net.score(batch_adapt_aug)
    else:
        s_pred = local_net.score(batch_adapt)

    # ---------- Step 4: Balanced cross-entropy on pseudo-labels (Eq. 11) ----------
    eps = 1e-7
    s_pred_clamp = s_pred.clamp(eps, 1 - eps)
    is_anom = y_pseudo > 0.5
    is_norm = ~is_anom
    n_a = int(is_anom.sum().item())
    n_n = int(is_norm.sum().item())
    loss_phi = torch.tensor(0.0, device=device)
    if n_a > 0:
        loss_phi = loss_phi - torch.log(s_pred_clamp[is_anom]).mean()
    if n_n > 0:
        loss_phi = loss_phi - torch.log(1.0 - s_pred_clamp[is_norm]).mean()

    # ---------- Step 5: Mutual smoothness loss (Eq. 9-10) ----------
    # Mutually-closest pairs in the ADAPTED-feature space within the batch.
    # We use the no-grad batch_adapt for the matching (just to pick pairs),
    # but the L1 loss uses s_pred (which has gradient through phi).
    with torch.no_grad():
        ba = batch_adapt  # (BP, D)
        # Pairwise distances within batch. For BP up to ~16k this is fine on
        # GPU; if you find it too heavy, chunk this too.
        d = torch.cdist(ba.detach(), ba.detach())
        d.fill_diagonal_(float('inf'))
        nn_idx = d.argmin(dim=1)  # (BP,) -- index of nearest patch
        # Mutual: a's nearest is b AND b's nearest is a.
        arange = torch.arange(BP, device=device)
        is_mutual = nn_idx[nn_idx] == arange
        # Keep only (a, b) with a < b to count each pair once.
        first_in_pair = is_mutual & (arange < nn_idx)
        pair_a = arange[first_in_pair]
        pair_b = nn_idx[first_in_pair]

    if pair_a.numel() > 0:
        loss_ms = (s_pred[pair_a] - s_pred[pair_b]).abs().mean()
    else:
        loss_ms = torch.tensor(0.0, device=device)

    # ---------- Step 6: Optimize ----------
    total = loss_phi + mle_lambda_ms * loss_ms
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    optimizer.step()

    return {
        'loss': float(total.item()),
        'loss_phi': float(loss_phi.item()),
        'loss_ms': float(loss_ms.item()),
        'n_pseudo_anom': n_a,
        'n_pseudo_norm': n_n,
        'n_mutual_pairs': int(pair_a.numel()),
        'n_ambig': int(ambig_mask.sum().item()),
    }


# ----------------------------------------------------------------------
# One full run for one anomaly
# ----------------------------------------------------------------------

@dataclass
class ConfigResult:
    anomaly: str
    n_epochs: int
    config_tag: str
    outdir: str
    best_auc_epoch: int
    best_auc: float
    final_auc: float


def plot_curves(metrics_log, save_path, config_tag):
    epochs = [m['epoch'] for m in metrics_log]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    ax = axes[0]
    ax.plot(epochs, [m['loss_phi'] for m in metrics_log], 'o-', label='L_phi (BCE)')
    ax.plot(epochs, [m['loss_ms'] for m in metrics_log], 's-', label='L_MS (mutual)')
    ax.set_xlabel('epoch'); ax.set_ylabel('loss')
    ax.set_yscale('log')
    ax.set_title('Loss components')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(epochs, [m['image_auc'] for m in metrics_log], 'o-', color='tab:green')
    ax.axhline(0.5, color='gray', ls='--', lw=0.8, label='chance')
    ax.set_xlabel('epoch'); ax.set_ylabel('image AUC')
    ax.set_ylim(0.45, 1.02)
    ax.set_title('Image-level anomaly detection AUC')
    ax.legend(); ax.grid(True, alpha=0.3)

    fig.suptitle(f'FUN-AD  |  {config_tag}', fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_one_anomaly(anomaly: str,
                    clean_arr: np.ndarray,
                    anom_arr: np.ndarray,
                    args,
                    device: torch.device,
                    outdir_root: Path) -> ConfigResult:
    config_tag = f'{anomaly}_funad'
    outdir = outdir_root / config_tag
    outdir.mkdir(parents=True, exist_ok=True)

    print(f'\n=========================================')
    print(f'  CONFIG: {config_tag}')
    print(f'=========================================')
    print(f'  clean: {clean_arr.shape}, anomaly: {anom_arr.shape}')

    dataset = MixedDataset(clean_arr, anom_arr)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=(device.type == 'cuda'))

    # ----- Phase A: extract patch features once with frozen ResNet50 -----
    print('  extracting patch features with frozen ResNet50...')
    extractor = ResNet50PatchExtractor().to(device).eval()
    all_feats_cpu, all_labels, grid_hw = extract_patch_features(extractor, loader, device)
    # all_feats_cpu: (N, P, C) on CPU. We'll move chunks to GPU during training.
    del extractor
    torch.cuda.empty_cache() if device.type == 'cuda' else None

    N, P, C = all_feats_cpu.shape
    print(f'  features cached: N={N} images, P={P} patches/image '
          f'({grid_hw[0]}x{grid_hw[1]}), C={C} channels')
    y_true = all_labels.numpy()

    # ----- Phase B: train Local-Net with FUN-AD's IRMB + losses -----
    local_net = LocalNet(in_dim=C,
                         adapted_dim=args.adapted_dim,
                         hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.Adam(local_net.parameters(), lr=args.lr)

    # Move all_feats to a single big tensor that lives on CPU; we'll index
    # into it each iteration to build mini-batches and the memory bank.
    # For training mini-batches we shuffle image indices each epoch.
    rng = np.random.default_rng(args.seed)
    indices = np.arange(N)

    metrics_log = []
    best_auc = -1.0; best_epoch = -1
    iters_per_epoch = max(1, N // args.batch_size)

    for ep in range(1, args.epochs + 1):
        rng.shuffle(indices)
        sum_phi = sum_ms = 0.0
        n_iters = 0
        for it in range(iters_per_epoch):
            sel = indices[it * args.batch_size:(it + 1) * args.batch_size]
            if len(sel) == 0:
                break
            batch_feats = all_feats_cpu[sel].to(device, non_blocking=True)
            stats = train_one_iter(
                local_net=local_net,
                batch_feats=batch_feats,
                all_feats=all_feats_cpu,
                optimizer=opt,
                tau_b=args.tau_b, tau_n=args.tau_n, tau_c=args.tau_c,
                mle_lambda_ms=args.lambda_ms,
                memory_bank_size=args.memory_bank_size,
                device=device,
                global_step=(ep - 1) * iters_per_epoch + it,
            )
            sum_phi += stats['loss_phi']
            sum_ms += stats['loss_ms']
            n_iters += 1

        # -------- per-epoch eval --------
        img_scores = compute_image_scores(local_net, all_feats_cpu, device)
        image_auc = sign_invariant_auc(y_true, img_scores)

        row = {
            'epoch': ep,
            'loss_phi': sum_phi / max(n_iters, 1),
            'loss_ms': sum_ms / max(n_iters, 1),
            'image_auc': image_auc,
            'score_mean_clean': float(img_scores[y_true == 0].mean()),
            'score_mean_anomaly': float(img_scores[y_true == 1].mean()),
        }
        metrics_log.append(row)

        if image_auc > best_auc:
            best_auc = image_auc
            best_epoch = ep
            # Save best per-image scores so we can plot scatters.
            np.savez_compressed(
                outdir / 'best_scores.npz',
                pcc=img_scores,    # use the same key 'pcc' so plot_pcc_scatters.py works
                y=y_true,
                epoch=ep,
            )

        if ep == 1 or ep % args.log_every == 0 or ep == args.epochs:
            print(f"    ep {ep:3d}/{args.epochs}  "
                  f"L_phi={row['loss_phi']:.4f}  L_ms={row['loss_ms']:.4f}  "
                  f"image_AUC={image_auc:.4f}  "
                  f"score_clean={row['score_mean_clean']:.3f}  "
                  f"score_anom={row['score_mean_anomaly']:.3f}")

    # ----- final-epoch artifacts -----
    final_scores = compute_image_scores(local_net, all_feats_cpu, device)
    final_auc = metrics_log[-1]['image_auc']
    np.savez_compressed(
        outdir / 'final_scores.npz',
        # Use 'pcc' as the score key so plot_pcc_scatters.py can be reused
        # unchanged on this output. The values are FUN-AD anomaly probs in
        # [0,1] where higher = more anomalous, NOT raw PCC. Plot semantics
        # remain valid (anomaly samples should sit higher than clean).
        pcc=final_scores,
        y=y_true,
        epoch=args.epochs,
    )

    with open(outdir / 'metrics_over_epochs.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_log[0].keys()))
        writer.writeheader()
        for m in metrics_log:
            writer.writerow(m)

    plot_curves(metrics_log, outdir / 'metrics_curves.png', config_tag)

    result = ConfigResult(
        anomaly=anomaly,
        n_epochs=args.epochs,
        config_tag=config_tag,
        outdir=str(outdir),
        best_auc_epoch=best_epoch,
        best_auc=best_auc,
        final_auc=final_auc,
    )
    with open(outdir / 'summary.json', 'w') as f:
        json.dump(asdict(result), f, indent=2)

    print(f'\n  Best image AUC: {best_auc:.4f} at epoch {best_epoch}')
    print(f'  Final image AUC: {final_auc:.4f}')
    return result


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def parse_resize(resize_str: str) -> Tuple[int, int]:
    s = resize_str.lower().replace('*', 'x').replace(',', 'x')
    parts = s.split('x')
    if len(parts) != 2:
        raise ValueError(f"--resize_to must be 'HxW' (e.g. '224x224'), got '{resize_str}'")
    return int(parts[0]), int(parts[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pkl', type=str, required=True)
    p.add_argument('--anomalies', nargs='+', required=True)
    p.add_argument('--clean_key', type=str, default='Normal')
    p.add_argument('--clean_count', type=int, default=5000)
    p.add_argument('--anomaly_count', type=int, default=500)
    # ResNet50 was pretrained at 224 input; matching that gives best features.
    p.add_argument('--resize_to', type=str, default='224x224')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=8,
                   help='Number of IMAGES per batch (paper uses 8). '
                        'Each image contributes P patches, so the effective '
                        'patch batch is much larger.')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--adapted_dim', type=int, default=256)
    p.add_argument('--hidden_dim', type=int, default=128)
    # FUN-AD thresholds (paper defaults).
    p.add_argument('--tau_b', type=float, default=0.1)
    p.add_argument('--tau_n', type=float, default=0.5)
    p.add_argument('--tau_c', type=float, default=0.9)
    p.add_argument('--lambda_ms', type=float, default=1.0)
    p.add_argument('--memory_bank_size', type=int, default=8192,
                   help='Maximum number of patch features in IRMB per iteration.')
    p.add_argument('--log_every', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', type=str, default='funad_probe')
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    target_h, target_w = parse_resize(args.resize_to)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    print(f'Loading {args.pkl}')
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

    all_results = []
    for i, anomaly in enumerate(args.anomalies, 1):
        if anomaly not in data:
            print(f"\n[warn] '{anomaly}' not in pkl; skipping. "
                  f"Available: {sorted(data.keys())}")
            continue
        n_a = min(args.anomaly_count, len(data[anomaly]))
        anom_arr = resize_stack(data[anomaly][:n_a], target_h, target_w)
        print(f'\n[{i}/{len(args.anomalies)}] starting {anomaly}...')
        r = run_one_anomaly(anomaly, clean_arr, anom_arr, args, device, outdir)
        all_results.append(r)

    if all_results:
        with open(outdir / 'all_configs_summary.json', 'w') as f:
            json.dump([asdict(r) for r in all_results], f, indent=2)
        with open(outdir / 'all_configs_summary.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(all_results[0]).keys()))
            writer.writeheader()
            for r in all_results:
                writer.writerow(asdict(r))

    print('\n' + '=' * 80)
    print('FUN-AD ALL CONFIGS SUMMARY')
    print('=' * 80)
    print(f"{'anomaly':<25} {'best_AUC':>9} {'best_ep':>8} {'final_AUC':>10}")
    print('-' * 80)
    for r in all_results:
        print(f"{r.anomaly:<25} {r.best_auc:>9.4f} {r.best_auc_epoch:>8d} "
              f"{r.final_auc:>10.4f}")
    print(f'\nAll outputs in: {outdir.resolve()}')


if __name__ == '__main__':
    main()