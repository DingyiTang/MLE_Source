"""
从 scores.npz 直接计算 AUC,无需重跑评测。

用法:
    python auc_from_npz.py                       # 默认读 results/scores.npz
    python auc_from_npz.py /path/to/scores.npz   # 指定文件

npz 里有 scores 和 labels。分类别 AUC 依赖测试集的固定拼接顺序:
  [ N 个 Normal(label=0) ] + [ 各异常类各1000帧, 按 ANOMALY_CLASSES 顺序 ]
脚本会用 label==0 的数量推断 Normal 段长度,再按每类 1000 帧切分。
若帧数结构对不上(比如这是光流方法的 npz),则只输出总体 AUC。
"""
import os
import sys
import json
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

# 异常类顺序必须和 dataset.py 里 ANOMALY_CLASSES 一致
ANOMALY_CLASSES = ["CarryObject", "Fighting", "Chasing", "Hiding", "Loitering",
                   "Protest", "PlayingWithBall", "SuddenRunning", "BagExchange", "Cycling"]
PER_CLASS_N = 1000   # pkl 里每个异常类的帧数


def main():
    npz_path = sys.argv[1] if len(sys.argv) > 1 else "results/scores.npz"
    if not os.path.isfile(npz_path):
        sys.exit(f"找不到文件: {npz_path}\n用法: python auc_from_npz.py [scores.npz路径]")

    d = np.load(npz_path)
    s = d["scores"].astype(np.float64)
    y = d["labels"].astype(np.int64)
    print(f"读取: {npz_path}")
    print(f"总帧 {len(y)} | 正常(0) {int((y==0).sum())} | 异常(1) {int((y==1).sum())}")

    # 分数若未归一化,这里做一次 min-max(不影响 AUC,只为打印一致)
    if s.max() > 1.0 or s.min() < 0.0:
        s = (s - s.min()) / (s.max() - s.min() + 1e-8)

    auc = roc_auc_score(y, s)
    ap = average_precision_score(y, s)
    print(f"\n=== Overall frame-level AUC: {auc:.4f} ===")
    print(f"Average Precision: {ap:.4f}")
    print(f"正常帧分均值 {s[y==0].mean():.4f} | 异常帧分均值 {s[y==1].mean():.4f}")

    # ---- 尝试分类别 AUC ----
    n_normal = int((y == 0).sum())
    n_anom = int((y == 1).sum())
    per_class = {}
    expected_anom = PER_CLASS_N * len(ANOMALY_CLASSES)

    can_split = (n_anom == expected_anom) and \
                np.all(y[:n_normal] == 0) and np.all(y[n_normal:] == 1)

    if can_split:
        print(f"\n{'class':>16} {'AUC':>8}")
        normal_s = s[:n_normal]
        offset = n_normal
        for c in ANOMALY_CLASSES:
            cls_s = s[offset:offset + PER_CLASS_N]
            offset += PER_CLASS_N
            yy = np.concatenate([np.zeros(n_normal), np.ones(PER_CLASS_N)])
            ss = np.concatenate([normal_s, cls_s])
            a = roc_auc_score(yy, ss)
            per_class[c] = float(a)
            print(f"{c:>16} {a:>8.4f}")
    else:
        print("\n[提示] 帧数结构和 GANomaly 测试集不匹配,跳过分类别 AUC。")
        print(f"       (期望异常帧 {expected_anom},实际 {n_anom};"
              f" 这可能是光流方法的 npz)")

    # ---- 保存 ----
    out_dir = os.path.dirname(os.path.abspath(npz_path))
    metrics = {
        "source_npz": os.path.abspath(npz_path),
        "overall_auc": float(auc),
        "average_precision": float(ap),
        "normal_score_mean": float(s[y == 0].mean()),
        "anomaly_score_mean": float(s[y == 1].mean()),
        "n_normal": n_normal, "n_anomaly": n_anom,
        "per_class_auc": per_class,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "metrics.txt"), "w") as f:
        f.write(f"AUC from {os.path.basename(npz_path)}\n")
        f.write("=" * 40 + "\n")
        f.write(f"Overall AUC        : {auc:.4f}\n")
        f.write(f"Average Precision  : {ap:.4f}\n")
        f.write(f"normal score mean  : {metrics['normal_score_mean']:.4f}\n")
        f.write(f"anomaly score mean : {metrics['anomaly_score_mean']:.4f}\n")
        if per_class:
            f.write("-" * 40 + "\n")
            f.write(f"{'class':>16}  {'AUC':>8}\n")
            for c, a in sorted(per_class.items(), key=lambda kv: -kv[1]):
                f.write(f"{c:>16}  {a:>8.4f}\n")

    print(f"\n已保存 metrics.json 和 metrics.txt 到: {out_dir}")


if __name__ == "__main__":
    main()