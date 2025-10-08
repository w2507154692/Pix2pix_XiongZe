import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import CtDataset
from discriminator_model import Discriminator
from generator_model import Generator
from utils import save_checkpoint, load_checkpoint, save_some_examples, transform_train, transform_val


def train_fn(epoch, disc, gen, loader, opt_disc, opt_gen, l1, bce, g_scaler, d_scaler):
    loop = tqdm(loader, leave=True)

    for idx, (x, y) in enumerate(loop):
        x, y = x.to(config.DEVICE), y.to(config.DEVICE)

        # 训练判别器
        with torch.amp.autocast(config.DEVICE): # 自动混合精度训练
            y_fake = gen(x)
            D_real = disc(x, y) # 输入真实图片，输出概率
            D_fake = disc(x, y_fake.detach()) # detach切断反向传播梯度链 # 输入虚假图片，输出概率
            D_real_loss = bce(D_real, torch.ones_like(D_real)) # 输入真实图片，输出概率产生的损失
            D_fake_loss = bce(D_fake, torch.zeros_like(D_real)) # 输入虚假图片，输出概率产生的损失
            D_loss = (D_real_loss + D_fake_loss) / 2

        disc.zero_grad()
        d_scaler.scale(D_loss).backward()
        d_scaler.step(opt_disc)
        d_scaler.update()

        # 训练生成器
        with torch.amp.autocast(config.DEVICE):
            D_fake = disc(x, y_fake)
            G_fake_loss = bce(D_fake, torch.ones_like(D_fake)) # 衡量生成的虚假图片使得判别器判为虚假的多少
            L1 = l1(y_fake, y) * config.L1_LAMBDA # 生成的图片和原图的相似损失
            G_loss = G_fake_loss + L1

        opt_gen.zero_grad()
        g_scaler.scale(G_loss).backward()
        g_scaler.step(opt_disc)
        g_scaler.update()

        if idx % 10 == 0:
            # 打印 loss
            loop.set_postfix({
                'D_loss': f"{D_loss.item():.4f}",
                'G_loss': f"{G_loss.item():.4f}",
            })
            # 日志保存
            with open("log_train", "a") as f:
                f.write(
                    f"epoch: {epoch}, iter: {idx}, D_loss: {D_loss.item():.4f}, "
                    f"G_loss: {G_loss.item():.4f}, L1: {L1.item():.4f}\n"
                )
def main():
    disc = Discriminator(in_channels=1).to(config.DEVICE)
    gen = Generator(in_channels=1).to(config.DEVICE)
    opt_disc = optim.Adam(disc.parameters(), lr=config.LEARNING_RATE, betas=(0.5, 0.999))
    opt_gen = optim.Adam(gen.parameters(), lr=config.LEARNING_RATE, betas=(0.5, 0.999))

    BCE = nn.BCEWithLogitsLoss()
    L1_LOSS = nn.L1Loss()

    if config.LOAD_MODEL:
        load_checkpoint(config.CHECKPOINT_GEN, gen, opt_gen, config.LEARNING_RATE)
        load_checkpoint(config.CHECKPOINT_DISC, disc, opt_disc, config.LEARNING_RATE)

    # 清空日志
    with open("log_train", "w") as f:
        f.write("")  # 或 pass

    train_dataset = CtDataset('./octa-500/train/OCT', './octa-500/train/OCTA', transform_train)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)
    g_scaler = torch.amp.GradScaler(device=config.DEVICE)
    d_scaler = torch.amp.GradScaler(device=config.DEVICE)
    val_dataset = CtDataset('./octa-500/validate/OCT', './octa-500/validate/OCTA', transform_val)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    for epoch in range(config.NUM_EPOCHS):
        print(f'epoch:{epoch}')
        train_fn(epoch, disc, gen, train_loader, opt_disc, opt_gen, L1_LOSS, BCE, g_scaler, d_scaler)

        if config.SAVE_MODEL and epoch % 5 == 0:
            save_checkpoint(gen, opt_gen, filename=config.CHECKPOINT_GEN)
            save_checkpoint(disc, opt_disc, filename=config.CHECKPOINT_DISC)

        save_some_examples(gen, val_loader, epoch, folder='evaluation')

if __name__ == '__main__':
    main()