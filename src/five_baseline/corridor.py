"""
Run baselines (GCL / DAST / ROADMAP / TMAE) on the Corridor pkl
================================================================
This adapter reuses the SAME data that the latent-probe (MLE) script consumes,
so the baseline AUCs are directly comparable to the MLE results.

It does NOT touch any baseline logic in main.py / baseline_*.py. It only:
  1. Loads the probe-style pkl:  data['data'][class_name] -> (N, H, W, C) arrays
  2. For each anomaly class, builds a mixed set (Normal + that anomaly), using the
     SAME per-class counts and resize as the probe script (for a fair comparison)
  3. Converts to the layout each baseline expects:
        - grayscale, channel-first  ->  (N, 1, H, W), float in [0,1], per-frame min-max
  4. Calls the baseline through main.py and computes frame-level AUC from the
     reconstruction error (PCC and MSE based), matching how the MLE side scores.

Usage
-----
# All 9 anomalies, all 4 baselines:
python run_baselines_corridor.py \
    --pkl /path/to/subset_images.pkl \
    --anomalies CarryObject Fighting Chasing Hiding Loitering Protest PlayingWithBall SuddenRunning BagExchange \
    --baselines gcl dast roadmap tmae \
    --epochs 50

# Quick smoke test (one anomaly, one baseline):
python run_baselines_corridor.py --pkl /path/to/subset_images.pkl \
    --anomalies Fighting --baselines gcl --epochs 5
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import main  # the baseline driver (cae_gcl_recon, dast_recon, roadmap_recon, tmae_recon)


# ----------------------------------------------------------------------
# Data loading: identical sampling/resize philosophy to the probe script
# ----------------------------------------------------------------------

def load_pkl(pkl_path):
    with open(pkl_path, 'rb') as f:
        raw = pickle.load(f)
    if 'data' in raw and isinstance(raw['data'], dict):
        return raw['data']
    return raw  # legacy flat dict


def to_gray_chw(arr, target_h, target_w):
    """(N, H, W, C) uint8/float  ->  (N, 1, target_h, target_w) float32 in [0,1].

    Converts to grayscale (to match the original baseline channel=1 setup) and
    applies the SAME per-frame min-max normalization used in test.py.
    """
    import cv2
    n = arr.shape[0]
    out = np.empty((n, 1, target_h, target_w), dtype=np.float32)
    for i in range(n):
        img = arr[i]
        if img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = img[:, :, 0]
        img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32)
        mn, mx = img.min(), img.max()
        if mx > mn:
            img = (img - mn) / (mx - mn + 1e-6)
        else:
            img = np.zeros_like(img)
        out[i, 0] = img
    return out


def build_mixed(data, clean_key, anomaly_key, clean_count, anomaly_count,
                target_h, target_w):
    """Return (combo, labels) where combo is (N,1,H,W) float32 and labels mark anomalies."""
    n_c = min(clean_count, len(data[clean_key]))
    n_a = min(anomaly_count, len(data[anomaly_key]))
    clean = to_gray_chw(data[clean_key][:n_c], target_h, target_w)
    anom = to_gray_chw(data[anomaly_key][:n_a], target_h, target_w)
    combo = np.concatenate([clean, anom], axis=0)
    labels = np.concatenate([np.zeros(n_c, dtype=np.int64),
                             np.ones(n_a, dtype=np.int64)])
    return combo, labels


# ----------------------------------------------------------------------
# Scoring: read per-frame PCC/MSE that the baselines already computed
# ----------------------------------------------------------------------


def auc_from_scores(rc_dict, labels, epochs):
    """Compute frame-level AUC from a baseline's rc_dict.

    IMPORTANT: rc_dict['RC'][ep] and rc_dict['MSE'][ep] already store per-frame
    PCC and MSE *scores* (shape (N,)), NOT reconstructed images. Each baseline
    in main.py computes these inside its eval loop and stores the resulting
    1-D arrays. So we use them directly.

    Anomaly score convention:
      - low PCC  => more anomalous  => anomaly_score = -PCC
      - high MSE => more anomalous  => anomaly_score =  MSE

    Returns (pcc_auc, mse_auc, used_epoch).
    """
    rc = rc_dict.get('RC', {})
    mse = rc_dict.get('MSE', {})
    used_ep = None
    for ep in range(epochs, 0, -1):
        if rc.get(ep) is not None and mse.get(ep) is not None:
            used_ep = ep
            break
    if used_ep is None:
        raise RuntimeError("No per-frame scores found in rc_dict['RC'] / rc_dict['MSE'].")

    pcc_scores = np.asarray(rc[used_ep]).squeeze()
    mse_scores = np.asarray(mse[used_ep]).squeeze()

    # Align labels: temporal baselines (dast/roadmap/tmae) may produce one score
    # per frame in the EVAL set (same length as labels for our usage, since we
    # pass combo as both combo1 and combo2). If length differs, align by tail.
    n_scores = len(pcc_scores)
    n_labels = len(labels)
    if n_scores != n_labels:
        if n_scores < n_labels:
            eval_labels = labels[-n_scores:]
        else:
            # scores longer than labels shouldn't happen, but guard anyway
            eval_labels = labels
            pcc_scores = pcc_scores[-n_labels:]
            mse_scores = mse_scores[-n_labels:]
    else:
        eval_labels = labels

    # sanity: need both classes present
    if len(np.unique(eval_labels)) < 2:
        raise RuntimeError(f"Only one class in eval labels after alignment "
                           f"(n_scores={n_scores}, n_labels={n_labels}).")

    pcc_auc = roc_auc_score(eval_labels, -pcc_scores)  # low pcc = anomalous
    mse_auc = roc_auc_score(eval_labels,  mse_scores)  # high mse = anomalous
    return float(pcc_auc), float(mse_auc), used_ep


# ----------------------------------------------------------------------
# Per-baseline runners
# ----------------------------------------------------------------------

def run_gcl(combo, channel, height, width, epochs, embed_num, batchsize):
    # Pass numpy: each baseline's Dataset handles conversion internally.
    # In particular, tmae's TemporalCubeDataset calls torch.from_numpy() inside
    # __getitem__, which requires the input to be a numpy array, not a tensor.
    rc = main.cae_gcl_recon(combo=combo, embed_num=embed_num, batchsize=batchsize,
                            channel=channel, height=height, width=width, command="True")
    return rc


def run_tmae(combo, channel, height, width, epochs, batchsize, T):
    rc = main.tmae_recon(combo=combo, T=T, batchsize=batchsize,
                         channel=channel, height=height, width=width,
                         epochs=epochs, command="True")
    return rc


def run_dast(combo, channel, height, width, epochs, batchsize, T):
    # dast/roadmap are temporal: combo1 = train sequence, combo2 = eval sequence.
    # We pass the same mixed clip as both (unsupervised: train and test share data),
    # matching the fully-unsupervised protocol used throughout the paper.
    rc = main.dast_recon(combo1=combo, combo2=combo, T=T, batchsize=batchsize,
                         channel=channel, height=height, width=width,
                         epochs=epochs, command="True")
    return rc


def run_roadmap(combo, channel, height, width, epochs, batchsize, T):
    rc = main.roadmap_recon(combo1=combo, combo2=combo, T=T, batchsize=batchsize,
                            channel=channel, height=height, width=width,
                            epochs=epochs, command="True")
    return rc


BASELINE_RUNNERS = {
    'gcl': run_gcl,
    'tmae': run_tmae,
    'dast': run_dast,
    'roadmap': run_roadmap,
}


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main_cli():
    p = argparse.ArgumentParser()
    p.add_argument('--pkl', type=str, required=True)
    p.add_argument('--anomalies', nargs='+', required=True)
    p.add_argument('--baselines', nargs='+', default=['gcl', 'dast', 'roadmap', 'tmae'],
                   choices=list(BASELINE_RUNNERS.keys()))
    p.add_argument('--clean_key', type=str, default='Normal')
    p.add_argument('--clean_count', type=int, default=5000)
    p.add_argument('--anomaly_count', type=int, default=500)
    p.add_argument('--resize_to', type=str, default='280x480',
                   help="Target HxW (must be divisible by 8). Default 280x480 matches "
                        "the original baseline Corridor setup.")
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--embed_num', type=int, default=32)
    p.add_argument('--T', type=int, default=5, help='Temporal window for dast/roadmap/tmae.')
    p.add_argument('--outdir', type=str, default='baseline_corridor_results')
    args = p.parse_args()

    h_str, w_str = args.resize_to.lower().replace('*', 'x').split('x')
    target_h, target_w = int(h_str), int(w_str)
    if target_h % 8 != 0 or target_w % 8 != 0:
        raise ValueError("resize_to H and W must both be divisible by 8.")

    channel = 1  # grayscale, matching original baseline
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.pkl}")
    data = load_pkl(args.pkl)
    if args.clean_key not in data:
        raise KeyError(f"clean key '{args.clean_key}' not in pkl. "
                       f"Available: {sorted(data.keys())}")

    results = []
    for anomaly in args.anomalies:
        if anomaly not in data:
            print(f"[warn] '{anomaly}' not in pkl; skipping. Available: {sorted(data.keys())}")
            continue
        combo, labels = build_mixed(data, args.clean_key, anomaly,
                                    args.clean_count, args.anomaly_count,
                                    target_h, target_w)
        print(f"\n=== anomaly={anomaly}  combo={combo.shape}  "
              f"(clean={int((labels==0).sum())}, anom={int((labels==1).sum())}) ===")

        for bl in args.baselines:
            print(f"  --> baseline: {bl}")
            runner = BASELINE_RUNNERS[bl]
            try:
                if bl in ('gcl',):
                    rc = runner(combo, channel, target_h, target_w,
                                args.epochs, args.embed_num, args.batch_size)
                else:
                    rc = runner(combo, channel, target_h, target_w,
                                args.epochs, args.batch_size, args.T)
            except Exception as e:
                print(f"      [error] {bl} on {anomaly} failed: {e}")
                results.append({'anomaly': anomaly, 'baseline': bl,
                                'error': str(e)})
                continue

            try:
                pcc_auc, mse_auc, used_ep = auc_from_scores(rc, labels, args.epochs)
                print(f"      epoch {used_ep}:  PCC-AUC={pcc_auc:.4f}  MSE-AUC={mse_auc:.4f}")
                results.append({'anomaly': anomaly, 'baseline': bl,
                                'epoch': used_ep, 'pcc_auc': pcc_auc, 'mse_auc': mse_auc})
            except Exception as e:
                print(f"      [error] scoring {bl} on {anomaly} failed: {e}")
                results.append({'anomaly': anomaly, 'baseline': bl,
                                'scoring_error': str(e)})

            with open(outdir / 'baseline_corridor_summary.json', 'w') as f:
                json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'anomaly':<18}{'baseline':<10}{'PCC-AUC':>10}{'MSE-AUC':>10}")
    print("-" * 70)
    for r in results:
        if 'pcc_auc' in r:
            print(f"{r['anomaly']:<18}{r['baseline']:<10}"
                  f"{r['pcc_auc']:>10.4f}{r['mse_auc']:>10.4f}")
        else:
            err = r.get('error') or r.get('scoring_error') or '?'
            print(f"{r['anomaly']:<18}{r['baseline']:<10}  [failed: {err[:30]}]")

    print(f"\nResults saved to {outdir.resolve()}/baseline_corridor_summary.json")


if __name__ == '__main__':
    main_cli()