import os

import numpy as np
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset


class CtDataset(Dataset):
    def __init__(self, input_dir, target_dir, transform=None):
        self.input_dir = input_dir
        self.target_dir = target_dir
        self.input_files = os.listdir(self.input_dir)
        self.target_files = os.listdir(self.target_dir)
        self.transform = transform

    def __len__(self):
        return len(self.input_files)

    def __getitem__(self, index):
        input_file, target_file = self.input_files[index], self.target_files[index]
        input_path, target_path = os.path.join(self.input_dir, input_file), os.path.join(self.target_dir, target_file)
        input_img, target_img = np.array(Image.open(input_path)), np.array(Image.open(target_path))

        # 数据增强
        if self.transform:
            aug = self.transform(image=input_img, target=target_img)
            input_img, target_img = aug['image'], aug['target']

        return T.ToTensor()(input_img), T.ToTensor()(target_img)

def test():
    from utils import transform_train
    data = CtDataset('./octa-500/train/OCT_6mm', './octa-500/train/OCTA_6mm', transform_train)
    # save_image(data[0][0] * 0.5 + 0.5, 'data[0][0].png')
    # save_image(data[0][1] * 0.5 + 0.5, 'data[0][1].png')
    print(data[0][0].shape)

if __name__ == '__main__':
    test()