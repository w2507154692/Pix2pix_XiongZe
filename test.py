import torch
import torch.nn as nn
import torch.optim as optim
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import CtDataset
from generator_model_6mm import Generator
from utils import load_checkpoint, transform_val, save_some_examples
from datetime import datetime


def test_fn(gen, loader):
    loop = tqdm(loader, leave=True)
    gen.eval()
    mae_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    count = 0
    log_buffer = []
    LOG_FLUSH_STEP = 50
    mae = nn.L1Loss(reduction='sum')

    for idx, (x, y) in enumerate(loop):
        x, y = x.to(config.DEVICE), y.to(config.DEVICE)
        with torch.no_grad():
            y_fake = gen(x)
            # 计算本batch的MAE
            batch_mae = mae(y_fake, y).item()
            mae_sum += batch_mae
            count += y.numel()
            # 计算PSNR和SSIM
            y_fake_np = y_fake.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            for i in range(config.BATCH_SIZE):
                psnr = compare_psnr(y_np[i].squeeze(), y_fake_np[i].squeeze(), data_range=1)
                ssim = compare_ssim(y_np[i].squeeze(), y_fake_np[i].squeeze(), data_range=1, multichannel=False)
                psnr_sum += psnr
                ssim_sum += ssim

        mean_mae = mae_sum / count if count > 0 else 0
        mean_psnr = psnr_sum / ((idx + 1) * config.BATCH_SIZE) if (idx + 1) * config.BATCH_SIZE > 0 else 0
        mean_ssim = ssim_sum / ((idx + 1) * config.BATCH_SIZE) if (idx + 1) * config.BATCH_SIZE > 0 else 0

        log_buffer.append(
            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
            f"mean_mae: {mean_mae:.6f}, mean_psnr: {mean_psnr:.2f}, mean_ssim: {mean_ssim*100:.2f} \n"
        )

        if idx % LOG_FLUSH_STEP == 0 and log_buffer:
            with open("log_test", "a") as f:
                f.writelines(log_buffer)
                f.flush()
            log_buffer.clear()

        if idx % 50 == 0:
            save_some_examples(x, y, y_fake, 0, idx, folder='test')

    # 最终均值
    mean_psnr = psnr_sum / (count // y_np[0].size) if count > 0 else 0
    mean_ssim = ssim_sum / (count // y_np[0].size) if count > 0 else 0

    # 把剩余日志一次性写入
    if log_buffer:
        with open("log_test", "a") as f:
            f.writelines(log_buffer)
            f.flush()

    with open("log_test", "a") as f:
        f.write(
            f"MAE: {mean_mae:.6f}, PSNR: {mean_psnr:.2f} dB, SSIM: {mean_ssim*100:.2f}%\n"
        )


def main():
    gen = Generator(in_channels=1).to(config.DEVICE)
    opt_gen = optim.Adam(gen.parameters(), lr=config.GEN_LEARNING_RATE, betas=(0.5, 0.999))

    if config.LOAD_MODEL:
        load_checkpoint(config.CHECKPOINT_LOAD, gen, opt_gen, config.GEN_LEARNING_RATE, folder='checkpoint_gen')

    # 清空日志
    with open("log_test", "w") as f:
        f.write("")  # 或 pass

    val_dataset = CtDataset('./octa-500/validate/OCT_6mm', './octa-500/validate/OCTA_6mm', transform_val)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)

    test_fn(gen, val_loader)


if __name__ == '__main__':
    main()