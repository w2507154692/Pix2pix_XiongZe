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
        self.transform_input = transform['input']
        self.transform_target = transform['target']

    def __len__(self):
        return len(self.input_files)

    def __getitem__(self, index):
        input_file, target_file = self.input_files[index], self.target_files[index]
        input_path, target_path = os.path.join(self.input_dir, input_file), os.path.join(self.target_dir, target_file)
        input_img, target_img = np.array(Image.open(input_path)), np.array(Image.open(target_path))

        if self.transform_input:
            input_img = self.transform_input(image=input_img)['image']
        if self.transform_target:
            target_img = self.transform_target(image=target_img)['image']

        return T.ToTensor()(input_img), T.ToTensor()(target_img)

def test():
    from utils import transform_train
    data = CtDataset('./octa-500/OCT_all', './octa-500/OCTA_all', transform_train)
    print(data[0][0].shape)

if __name__ == '__main__':
    test()