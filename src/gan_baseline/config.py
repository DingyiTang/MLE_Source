"""
GANomaly (Akcay et al. 2018) 在 IITB-Corridor pkl 子集上的单图像异常检测。
单帧方法:不需要光流/时序。只用 Normal 帧训练,异常分 = 编码隐向量重建误差。
全部数据来自 pkl,跑在 cae_env。
"""
import os

# ---- 数据 ----
PKL_PATH = "/blue/iruchkin/tang.dingyi/corridor/subset_10k_1k/subset_images.pkl"

# ---- 工作目录(放 /blue,别放 /home)----
WORK_DIR   = "/blue/iruchkin/tang.dingyi/GANomaly"
CKPT_DIR   = os.path.join(WORK_DIR, "checkpoints")
RESULT_DIR = os.path.join(WORK_DIR, "results")

# ---- 类别 ----
NORMAL_CLASS = "Normal"
ANOMALY_CLASSES = ["CarryObject", "Fighting", "Chasing", "Hiding", "Loitering",
                   "Protest", "PlayingWithBall", "SuddenRunning", "BagExchange", "Cycling"]

# ---- 训练/测试划分 ----
# Normal 帧切分:前 TRAIN_RATIO 训练,剩下做测试负样本。
TRAIN_RATIO = 0.9

# ---- 图像 ----
IMG_SIZE = 64        # GANomaly 原文用 64x64;小图训练快、够用。原帧会 resize 过去。
N_CHANNELS = 3

# ---- 模型 ----
NZ  = 100            # 隐向量维度
NGF = 64             # 生成器特征基数
NDF = 64             # 判别器特征基数

# ---- 训练超参(GANomaly 原文设定)----
EPOCHS     = 20
BATCH_SIZE = 64
LR         = 2e-4
BETA1      = 0.5
NUM_WORKERS = 4

# 损失权重(GANomaly 原文: w_adv=1, w_con=50, w_enc=1)
W_ADV = 1.0
W_CON = 50.0
W_ENC = 1.0

SEED = 42
