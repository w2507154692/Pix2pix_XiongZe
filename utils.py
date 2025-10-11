"""
工具
"""

import os

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image

import config


# 保存输入图、真实图、预测图（三张图合在一起）
def save_some_examples(x, y, y_fake, epoch, iter, folder):
    if not os.path.exists(folder):
        os.makedirs(folder)

    # 取第一张图片，shape (B, 1, H, W)
    x_img = x[0].detach().cpu()
    y_img = y[0].detach().cpu()
    y_fake_img = y_fake[0].detach().cpu()

    def denorm(img):
        # 归一化到 [-1, 1] -> [0, 255]
        img = img.squeeze().numpy()  # (H, W)
        img = (img * 0.5) + 0.5     # [0, 1]
        img = np.clip(img * 255.0, 0, 255)
        return img.astype(np.uint8)

    x_np = denorm(x_img)
    y_np = denorm(y_img)
    y_fake_np = denorm(y_fake_img)

    concat_img = np.concatenate([x_np, y_np, y_fake_np], axis=1)  # (H, 3*W)
    im = Image.fromarray(concat_img)
    save_path = os.path.join(folder, f"epoch{epoch}_iter{iter}.png")
    im.save(save_path)

# 保存模型权重
def save_checkpoint(epoch, model, optimizer, filename, folder):
    if not os.path.exists(folder):
        os.makedirs(folder)

    print('=> 保存权重')
    checkpoint = {
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict()
    }
    save_path = os.path.join(folder, f'{epoch}_{filename}')
    torch.save(checkpoint, save_path)

# 加载模型权重
def load_checkpoint(checkpoint_file, model, optimizer, lr, folder):
    load_path = os.path.join(folder, checkpoint_file)

    if not os.path.exists(load_path):
        print(f"=> 权重 '{load_path}' 不存在")
        return

    print('=> 加载权重')
    checkpoint = torch.load(load_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer'])

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

# 解决 Unet 需要拼接的两个特征图尺寸不一致问题，进行裁剪
def center_crop(tensor, target_shape):
    _, _, h, w = tensor.shape
    th, tw = target_shape
    x1 = (h - th) // 2
    y1 = (w - tw) // 2
    return tensor[:, :, x1:x1 + th, y1:y1 + tw]

# 梯度惩罚，避免判别器过拟合
def compute_gradient_penalty(disc, x, real_y, fake_y):
    batch_size = real_y.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=real_y.device)
    interpolates = alpha * real_y + (1 - alpha) * fake_y
    interpolates.requires_grad_(True)

    d_interpolates = disc(x, interpolates)
    fake = torch.ones(d_interpolates.size(), device=real_y.device, requires_grad=False)

    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_norm = gradients.norm(2, dim=1)
    # 防止梯度爆炸
    gradient_norm = torch.clamp(gradient_norm, min=0, max=10)
    gp = ((gradient_norm - 1) ** 2).mean()
    gp = torch.clamp(gp, max=10)
    return gp

# 数据增强
transform_train = A.Compose([
    # A.HorizontalFlip(p=0.2),
    A.ColorJitter(p=0.2),
    # A.Affine(scale=(0.8, 1.2), translate_percent=0.0625, rotate=(-45, 45), p=0.2),
    A.Normalize(mean=0.5, std=0.5, max_pixel_value=255.0),
],
additional_targets={'target': 'image'}, is_check_shapes=False)

transform_val = A.Compose([
    A.Normalize(mean=0.5, std=0.5, max_pixel_value=255.0),
],
additional_targets={'target': 'image'}, is_check_shapes=False)