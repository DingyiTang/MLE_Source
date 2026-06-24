"""
GANomaly 评测。
异常分 = ||z - z_hat||_1 (隐向量重建误差),每帧一个标量。
分数按 min-max 归一化后算 frame-level AUC。
输出:总体 AUC + 每个异常类单独 vs 留出 Normal 的 AUC。
"""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

import config as C
from dataset import get_splits, FrameDataset, _load_pkl
from models import NetG


@torch.no_grad()
def score_frames(netg, frames, device):
    """返回每帧异常分 ndarray。"""
    ds = FrameDataset(frames)
    dl = DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=False,
                    num_workers=C.NUM_WORKERS)
    scores = []
    for x in dl:
        x = x.to(device)
        _, z, z_hat = netg(x)
        # 隐向量 L1 误差,按样本求均值 -> 标量分数
        s = (z - z_hat).abs().flatten(1).mean(dim=1)
        scores.append(s.cpu().numpy())
    return np.concatenate(scores)


def main():
    os.makedirs(C.RESULT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    ckpt = torch.load(os.path.join(C.CKPT_DIR, "ganomaly_latest.pth"),
                      map_location=device, weights_only=True)
    netg = NetG().to(device); netg.load_state_dict(ckpt["netg"]); netg.eval()

    train_frames, test_frames, test_labels = get_splits()
    n_normal_test = int((test_labels == 0).sum())
    print(f"测试: 正常 {n_normal_test} + 异常 {int((test_labels==1).sum())} = {len(test_labels)}")

    scores = score_frames(netg, test_frames, device)
    # min-max 归一化(GANomaly 惯例)
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    auc = roc_auc_score(test_labels, scores)
    ap = average_precision_score(test_labels, scores)
    print(f"\n=== Overall frame-level AUC: {auc:.4f} ===")
    print(f"Average Precision: {ap:.4f}")
    print(f"正常帧分均值 {scores[test_labels==0].mean():.3f} | "
          f"异常帧分均值 {scores[test_labels==1].mean():.3f}")

    # ---- 分类别 AUC: 每个异常类 vs 留出 Normal ----
    # 重建 test_frames 的结构: 前 n_normal_test 个是 Normal,后面按 ANOMALY_CLASSES 顺序各1000
    print(f"\n{'class':>16} {'AUC':>8}")
    normal_scores = scores[:n_normal_test]
    normal_lbl = np.zeros(n_normal_test, dtype=np.int64)
    offset = n_normal_test
    obj = _load_pkl()
    per_class = {}
    for c in C.ANOMALY_CLASSES:
        n = len(obj["data"][c])
        cls_scores = scores[offset:offset+n]
        offset += n
        y = np.concatenate([normal_lbl, np.ones(n, dtype=np.int64)])
        s = np.concatenate([normal_scores, cls_scores])
        a = roc_auc_score(y, s)
        per_class[c] = a
        print(f"{c:>16} {a:>8.4f}")

    np.savez(os.path.join(C.RESULT_DIR, "scores.npz"),
             scores=scores, labels=test_labels)
    print("\n分数已存:", os.path.join(C.RESULT_DIR, "scores.npz"))
    print(f"\n对比参考: 之前光流方法 AUC≈0.61")


if __name__ == "__main__":
    main()
