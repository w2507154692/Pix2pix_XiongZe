import numpy as np
import os
import natsort
from PIL import Image
from skimage import transform

# --------- 6mm OCT 原始bmp转为npy ---------
bmpfile_path = '/home/Data/OCTA-500/OCTA_6mm/OCT'       # 原始OCT BMP图像路径
npzfile_path = '/home/Data/OCTA-500/OCTA_6mm/OCT_npy'   # 保存npy格式的目标路径
ctlist = os.listdir(bmpfile_path)                        # 获取所有病例/样本文件夹
ctlist = natsort.natsorted(ctlist)                       # 自然排序，确保顺序一致
for ct in ctlist:
    data = []                                            # 存放该病例的所有Bscan图像
    bscanlist = os.listdir(os.path.join(bmpfile_path, ct))   # 该病例下所有Bscan文件
    bscanlist = natsort.natsorted(bscanlist)                 # 自然排序
    for bscan in bscanlist:
        # 读取bmp图像，并resize为(400,128)，转为numpy数组
        data.append(np.array(Image.open(os.path.join(bmpfile_path, ct, bscan)).resize((400, 128))))
    # 保存为npy文件，文件名为病例名
    np.save(os.path.join(npzfile_path, ct), data)

# --------- 6mm OCTA 原始bmp转为npy ---------
bmpfile_path = '/home/Data/OCTA-500/OCTA_6mm/OCTA'
npzfile_path = '/home/Data/OCTA-500/OCTA_6mm/OCTA_npy'
ctlist = os.listdir(bmpfile_path)
ctlist = natsort.natsorted(ctlist)
for ct in ctlist:
    data = []
    bscanlist = os.listdir(os.path.join(bmpfile_path, ct))
    bscanlist = natsort.natsorted(bscanlist)
    for bscan in bscanlist:
        data.append(np.array(Image.open(os.path.join(bmpfile_path, ct, bscan)).resize((400, 128))))
    np.save(os.path.join(npzfile_path, ct), data)

# --------- 3mm OCT 原始bmp转为npy ---------
bmpfile_path = '/home/Data/OCTA-500/OCTA_3mm/OCT'
npzfile_path = '/home/Data/OCTA-500/OCTA_3mm/OCT_npy'
ctlist = os.listdir(bmpfile_path)
ctlist = natsort.natsorted(ctlist)
for ct in ctlist:
    data = []
    bscanlist = os.listdir(os.path.join(bmpfile_path, ct))
    bscanlist = natsort.natsorted(bscanlist)
    for bscan in bscanlist:
        # 3mm数据resize为(304,128)
        data.append(np.array(Image.open(os.path.join(bmpfile_path, ct, bscan)).resize((304, 128))))
    np.save(os.path.join(npzfile_path, ct), data)

# --------- 3mm OCTA 原始bmp转为npy ---------
bmpfile_path = '/home/Data/OCTA-500/OCTA_3mm/OCTA'
npzfile_path = '/home/Data/OCTA-500/OCTA_3mm/OCTA_npy'
ctlist = os.listdir(bmpfile_path)
ctlist = natsort.natsorted(ctlist)
for ct in ctlist:
    data = []
    bscanlist = os.listdir(os.path.join(bmpfile_path, ct))
    bscanlist = natsort.natsorted(bscanlist)
    for bscan in bscanlist:
        data.append(np.array(Image.open(os.path.join(bmpfile_path, ct, bscan)).resize((304, 128))))
    np.save(os.path.join(npzfile_path, ct), data)