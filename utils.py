import os

import albumentations as A
import torch
from torchvision.utils import save_image

import config


def save_some_examples(gen, val_loader, epoch, folder):
    if not os.path.exists(folder):
        os.makedirs(folder)

    x, y = next(iter(val_loader))
    x, y = x.to(config.DEVICE), y.to(config.DEVICE)
    gen.eval()
    with torch.no_grad():
        y_fake = gen(x)
        y_fake = y_fake * 0.5 + 0.5 # 取消归一化
        save_image(y_fake, folder + f'/y_gen_{epoch}.png')
        save_image(x * 0.5 + 0.5, folder + f'/input_{epoch}.png')
        if epoch == 1:
            save_image(y * 0.5 + 0.5, folder + f'/label_{epoch}.png')
    gen.train()

def save_checkpoint(model, optimizer, filename):
    print('=> 保存权重')
    checkpoint = {
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict()
    }
    torch.save(checkpoint, filename)

def load_checkpoint(checkpoint_file, model, optimizer, lr):
    if not os.path.exists(checkpoint_file):
        print(f"=> 权重 '{checkpoint_file}' 不存在")
        return

    print('=> 加载权重')
    checkpoint = torch.load(checkpoint_file, map_location=config.DEVICE)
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

transform_train_input = A.Compose([
    A.Resize(width=304, height=128),
    A.HorizontalFlip(p=0.2),
    A.ColorJitter(p=0.2),
    A.Affine(scale=(0.8, 1.2), translate_percent=0.0625, rotate=(-45, 45), p=0.2),
    A.Normalize(mean=0.5, std=0.5, max_pixel_value=255.0),
])

transform_train_target = A.Compose([
    A.Resize(width=304, height=128),
    A.Normalize(mean=0.5, std=0.5, max_pixel_value=255.0),
])

transform_train = {'input': transform_train_input, 'target': transform_train_target}

transform_val_input = A.Compose([
    A.Normalize(mean=0.5, std=0.5, max_pixel_value=255.0),
])

transform_val_target = A.Compose([
    A.Normalize(mean=0.5, std=0.5, max_pixel_value=255.0),
])

transform_val = {'input': transform_val_input, 'target': transform_val_target}