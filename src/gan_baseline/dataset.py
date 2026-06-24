"""
数据加载:直接从 pkl 读帧。
- 训练集: Normal 前 TRAIN_RATIO 部分(只用正常,OCC)。
- 测试集: Normal 剩余部分(label=0) + 全部异常类帧(label=1)。
像素 uint8 [0,255] -> resize 到 IMG_SIZE -> [-1,1] CHW tensor。
pkl 标签可信(异常帧已用 .npy 筛过),故 label 直接按 class 给。
"""
import pickle
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
import config as C

_PKL_CACHE = None
def _load_pkl():
    global _PKL_CACHE
    if _PKL_CACHE is None:
        with open(C.PKL_PATH, "rb") as f:
            _PKL_CACHE = pickle.load(f)
    return _PKL_CACHE


def _prep(img_uint8, size=C.IMG_SIZE):
    """HWC uint8[0,255] -> CHW float[-1,1] tensor, resize 到 size。"""
    img = cv2.resize(img_uint8, (size, size), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0          # [0,1]
    t = torch.from_numpy(img).permute(2, 0, 1)     # CHW
    return t * 2.0 - 1.0                           # [-1,1]


def get_splits():
    """返回 (train_frames, test_frames, test_labels)。
    train_frames: ndarray (Ntr,H,W,3) uint8
    test_frames : ndarray (Nte,H,W,3) uint8
    test_labels : ndarray (Nte,) int  (0正常/1异常)
    """
    obj = _load_pkl()
    data = obj["data"]
    normal = data[C.NORMAL_CLASS]                  # (10333,216,384,3)
    n_tr = int(len(normal) * C.TRAIN_RATIO)

    train_frames = normal[:n_tr]
    test_normal = normal[n_tr:]

    # 异常帧全部进测试
    anom_list = [data[c] for c in C.ANOMALY_CLASSES]
    test_anom = np.concatenate(anom_list, axis=0)

    test_frames = np.concatenate([test_normal, test_anom], axis=0)
    test_labels = np.concatenate([
        np.zeros(len(test_normal), dtype=np.int64),
        np.ones(len(test_anom), dtype=np.int64),
    ])
    return train_frames, test_frames, test_labels


class FrameDataset(Dataset):
    def __init__(self, frames, labels=None, size=C.IMG_SIZE):
        self.frames = frames
        self.labels = labels
        self.size = size

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        x = _prep(self.frames[idx], self.size)
        if self.labels is None:
            return x
        return x, int(self.labels[idx])
