import os
import natsort
from torch.utils.data.dataset import Dataset
from torchvision import transforms
import torch
import numpy as np
import cv2
import random
from skimage import transform
from skimage.util import random_noise
from skimage.filters import gaussian


class CubeDataset(Dataset):
    def __init__(self, data_dir, data_id, data_size, modality, is_dataaug=True):
        """
        CubeDataset用于多模态医学图像数据的加载与增强

        参数说明：
        data_dir: 数据集主目录
        data_id: 数据索引范围 [起始, 终止)，如[0,100]表示选取前100张
        data_size: (H, W) 图像尺寸
        modality: 模态列表，最后一个通常为标签文件夹，其余为数据模态
        is_dataaug: 是否进行数据增强（augmentation）
        """
        self.is_dataaug = is_dataaug
        self.datanum = data_id[1] - data_id[0]  # 样本数量
        self.modality = modality  # 模态列表
        self.data_size = data_size  # 图像尺寸
        self.modalitynum = len(modality) - 1  # 数据模态数量（不包括label）
        self.datasetlist = {'data': {}, 'label': {}}  # 用于存储所有图片路径

        for modal in modality:
            if modal != modality[-1]:  # 数据模态
                self.datasetlist['data'].update({modal: {}})
                imglist = os.listdir(os.path.join(data_dir, modal))
                imglist = natsort.natsorted(imglist)  # 名称自然排序，保证多模态配对一致
                # 只选取指定范围内的图片
                for img in imglist[data_id[0]:data_id[1]]:
                    self.datasetlist['data'][modal].update({img: {}})
                    imgaddress = os.path.join(data_dir, modal, img)
                    self.datasetlist['data'][modal][img] = imgaddress  # 记录路径
            else:  # 标签模态
                imglist = os.listdir(os.path.join(data_dir, modal))
                imglist = natsort.natsorted(imglist)
                for img in imglist[data_id[0]:data_id[1]]:
                    self.datasetlist['label'].update({img: {}})
                    labeladdress = os.path.join(data_dir, modal, img)
                    self.datasetlist['label'][img] = labeladdress  # 记录标签路径

    def __getitem__(self, index):
        """
        根据索引返回一组多模态图像和标签

        返回：
        data: shape=(模态数,H,W)的numpy数组
        label: shape=(H,W)的numpy数组
        name: 当前图片名（用于追溯）
        """
        # 初始化数据和标签
        data = np.zeros((self.modalitynum, self.data_size[0], self.data_size[1]))
        label = np.zeros((self.data_size[0], self.data_size[1]))

        for i, modal in enumerate(self.modality):
            if modal != self.modality[-1]:  # 数据模态
                name = list(self.datasetlist['data'][modal])[index]
                # 读取灰度图像并转为float32，存入对应通道
                data[i, :, :] = cv2.imread(self.datasetlist['data'][modal][name], cv2.IMREAD_GRAYSCALE).astype(
                    np.float32)
            else:  # 标签
                name = list(self.datasetlist['label'])[index]
                label[:, :] = cv2.imread(self.datasetlist['label'][name], cv2.IMREAD_GRAYSCALE).astype(np.float32)

        # 数据增强（如需）
        if self.is_dataaug:
            data, label = self.augmentation(data, label)

        # numpy转torch tensor，保证内存连续性
        data = torch.from_numpy(np.ascontiguousarray(data))
        label = torch.from_numpy(np.ascontiguousarray(label))
        return data, label, name

    def __len__(self):
        """
        返回数据集样本总数
        """
        return self.datanum

    def augmentation(self, image, annotation):
        """
        图像增强：随机旋转、上下翻转、左右翻转
        输入/输出：
            image: shape=(模态数,H,W)
            annotation: shape=(H,W)
        """
        # 随机旋转
        if torch.randint(0, 4, (1,)) == 0:
            angle = torch.randint(-30, 30, (1,))
            for i in range(self.modalitynum):
                image[i, :, :] = transform.rotate(image[i, :, :], angle)
            annotation = transform.rotate(annotation, angle)

        # 随机上下翻转
        if torch.randint(0, 4, (1,)) == 0:
            for i in range(self.modalitynum):
                image[i, :, :] = np.flipud(image[i, :, :])
            annotation = np.flipud(annotation)

        # 随机左右翻转
        if torch.randint(0, 4, (1,)) == 0:
            for i in range(self.modalitynum):
                image[i, :, :] = np.fliplr(image[i, :, :])
            annotation = np.fliplr(annotation)

        '''
        # 随机加高斯噪声（如有需要可启用）
        if torch.randint(0, 4, (1,)) == 0:
            for i in range(self.modalitynum):
                image[i, :, :] = random_noise(image[i, :, :], mode='gaussian')
        '''
        return image, annotation
