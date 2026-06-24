"""
GANomaly 训练。只用 Normal 帧(OCC)。
损失:
  生成器: w_adv * feature_matching + w_con * L1(x,x_hat) + w_enc * L2(z,z_hat)
  判别器: BCE(real=1, fake=0)
"""
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as C
from dataset import get_splits, FrameDataset
from models import NetG, NetD, weights_init


def main():
    os.makedirs(C.CKPT_DIR, exist_ok=True)
    torch.manual_seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_frames, _, _ = get_splits()
    print(f"训练帧(Normal): {len(train_frames)}")
    ds = FrameDataset(train_frames)
    dl = DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=True,
                    num_workers=C.NUM_WORKERS, drop_last=True)

    netg = NetG().to(device); netg.apply(weights_init)
    netd = NetD().to(device); netd.apply(weights_init)

    optg = torch.optim.Adam(netg.parameters(), lr=C.LR, betas=(C.BETA1, 0.999))
    optd = torch.optim.Adam(netd.parameters(), lr=C.LR, betas=(C.BETA1, 0.999))

    l_adv = nn.MSELoss()   # feature matching
    l_con = nn.L1Loss()    # 重建
    l_enc = nn.MSELoss()   # 隐向量
    bce   = nn.BCELoss()

    for epoch in range(C.EPOCHS):
        t0 = time.time()
        netg.train(); netd.train()
        for i, x in enumerate(dl):
            x = x.to(device)
            bs = x.size(0)
            real_lbl = torch.ones(bs, device=device)
            fake_lbl = torch.zeros(bs, device=device)

            # ---- 判别器 ----
            optd.zero_grad()
            x_hat, _, _ = netg(x)
            out_real, _ = netd(x)
            out_fake, _ = netd(x_hat.detach())
            loss_d = bce(out_real, real_lbl) + bce(out_fake, fake_lbl)
            loss_d.backward()
            optd.step()

            # ---- 生成器 ----
            optg.zero_grad()
            x_hat, z, z_hat = netg(x)
            _, feat_real = netd(x)
            _, feat_fake = netd(x_hat)
            err_adv = l_adv(feat_fake, feat_real)
            err_con = l_con(x_hat, x)
            err_enc = l_enc(z_hat, z)
            loss_g = C.W_ADV*err_adv + C.W_CON*err_con + C.W_ENC*err_enc
            loss_g.backward()
            optg.step()

            if i % 50 == 0:
                print(f"ep{epoch} it{i}/{len(dl)} "
                      f"D={loss_d.item():.3f} G={loss_g.item():.3f} "
                      f"(adv={err_adv.item():.3f} con={err_con.item():.3f} enc={err_enc.item():.3f})")

        print(f"== epoch {epoch} done in {time.time()-t0:.0f}s ==")
        torch.save({"netg": netg.state_dict(), "netd": netd.state_dict()},
                   os.path.join(C.CKPT_DIR, "ganomaly_latest.pth"))

    print("训练完成,权重:", os.path.join(C.CKPT_DIR, "ganomaly_latest.pth"))


if __name__ == "__main__":
    main()
