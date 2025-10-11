import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import CtDataset
from discriminator_model import Discriminator
from generator_model_6mm import Generator
from utils import save_checkpoint, load_checkpoint, save_some_examples, transform_train, compute_gradient_penalty
from datetime import datetime


def train_fn(epoch, disc, gen, train_loader, opt_disc, opt_gen, l1, bce, g_scaler, d_scaler,
             d_loss_threshold=0.3, extra_gen_steps=15, lambda_gp=10):
    loop = tqdm(train_loader, leave=True)
    log_buffer = []

    with open('log_train', 'a') as f:
        for idx, (x, y) in enumerate(loop):
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)

            # 判别器训练
            with torch.amp.autocast(config.DEVICE):
                y_fake = gen(x)
                D_real = disc(x, y)
                D_fake = disc(x, y_fake.detach())
                D_real_loss = bce(D_real, torch.ones_like(D_real))
                D_fake_loss = bce(D_fake, torch.zeros_like(D_real))
                D_loss = (D_real_loss + D_fake_loss) / 2

                # 判别器梯度惩罚，避免判别器学习太快，但是有问题，没有采用
                # gp = compute_gradient_penalty(disc, x, y, y_fake.detach())
                # D_loss = D_loss + lambda_gp * gp

            disc.zero_grad()
            d_scaler.scale(D_loss).backward()
            d_scaler.step(opt_disc)
            d_scaler.update()

            # 生成器训练主步
            with torch.amp.autocast(config.DEVICE):
                D_fake = disc(x, y_fake)
                G_fake_loss = bce(D_fake, torch.ones_like(D_fake))
                L1 = l1(y_fake, y) * config.L1_LAMBDA
                G_loss = G_fake_loss + L1

            opt_gen.zero_grad()
            g_scaler.scale(G_loss).backward()
            g_scaler.step(opt_gen)
            g_scaler.update()

            # 如果判别器太强，生成器多训练几步
            if D_loss.item() < d_loss_threshold:
                for _ in range(extra_gen_steps):
                    with torch.amp.autocast(config.DEVICE):
                        y_fake = gen(x)  # 重新生成
                        D_fake = disc(x, y_fake)
                        G_fake_loss = bce(D_fake, torch.ones_like(D_fake))
                        L1 = l1(y_fake, y) * config.L1_LAMBDA
                        G_loss = G_fake_loss + L1

                    opt_gen.zero_grad()
                    g_scaler.scale(G_loss).backward()
                    g_scaler.step(opt_gen)
                    g_scaler.update()

            # 十步记录，一百步保存日志，三百步保存样本图
            if idx % 10 == 0:
                loop.set_postfix({
                    'D_loss': f"{D_loss.item():.4f}",
                    'G_loss': f"{G_loss.item():.4f}",
                })
                log_buffer.append(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"epoch: {epoch}, iter: {idx}, D_loss: {D_loss.item():.4f}, "
                    f"G_loss: {G_loss.item():.4f}, L1: {L1.item():.4f}\n"
                )
            if idx % 100 == 0 and log_buffer:
                f.writelines(log_buffer)
                f.flush()
                log_buffer.clear()
            if idx % 300 == 0 and idx != 0:
                save_some_examples(x, y, y_fake, epoch, idx, folder='train_examples')

    # 将日志缓存全部写入
    with open('log_train', 'a') as f:
        f.writelines(log_buffer)
        f.flush()


def main():
    disc = Discriminator(in_channels=1).to(config.DEVICE)
    gen = Generator(in_channels=1).to(config.DEVICE)
    opt_disc = optim.Adam(disc.parameters(), lr=config.DISC_LEARNING_RATE, betas=(0.5, 0.999))
    opt_gen = optim.Adam(gen.parameters(), lr=config.GEN_LEARNING_RATE, betas=(0.5, 0.999))

    BCE = nn.BCEWithLogitsLoss()
    L1_LOSS = nn.L1Loss()

    if config.LOAD_MODEL:
        load_checkpoint(config.CHECKPOINT_DISC, disc, opt_disc, config.DISC_LEARNING_RATE, folder='checkpoint_disc')
        load_checkpoint(config.CHECKPOINT_GEN, gen, opt_gen, config.GEN_LEARNING_RATE, folder='checkpoint_gen')

    # 清空日志
    with open("log_train", "w") as f:
        f.write("")  # 或 pass

    train_dataset = CtDataset('./octa-500/train/OCT_6mm_selected', './octa-500/train/OCTA_6mm_selected', transform_train)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)
    g_scaler = torch.amp.GradScaler(device=config.DEVICE)
    d_scaler = torch.amp.GradScaler(device=config.DEVICE)

    for epoch in range(config.NUM_EPOCHS):
        print(f'epoch:{epoch}')
        train_fn(epoch, disc, gen, train_loader, opt_disc, opt_gen, L1_LOSS, BCE, g_scaler, d_scaler)

        save_checkpoint(epoch, disc, opt_disc, filename=config.CHECKPOINT_DISC, folder='checkpoint_disc')
        save_checkpoint(epoch, gen, opt_gen, filename=config.CHECKPOINT_GEN, folder='checkpoint_gen')


if __name__ == '__main__':
    main()