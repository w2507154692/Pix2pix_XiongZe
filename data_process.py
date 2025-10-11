"""
数据处理脚本
"""

import os
import random
import shutil
from tqdm import tqdm

# 将所有病人图片放到一起并编号 OCT
def process_data_OCT():
    src_root = './octa-500/OCT'
    dst_dir = './octa-500/OCT_all'     # 目标目录
    os.makedirs(dst_dir, exist_ok=True)

    for dirname in os.listdir(src_root):
        dirpath = os.path.join(src_root, dirname)
        if not os.path.isdir(dirpath):
            continue
        # 获取该目录下所有bmp图片，按数字顺序排序（假设文件名为1.bmp、2.bmp、…）
        bmp_files = [f for f in os.listdir(dirpath) if f.lower().endswith('.bmp')]
        # 提取数字并排序
        def get_num(filename):
            return int(os.path.splitext(filename)[0]) if os.path.splitext(filename)[0].isdigit() else float('inf')
        bmp_files = sorted(bmp_files, key=get_num)
        for idx, bmp in enumerate(bmp_files, 1):  # 从1开始编号
            src_file = os.path.join(dirpath, bmp)
            dst_filename = f'{dirname}{str(idx).zfill(3)}.bmp'
            dst_file = os.path.join(dst_dir, dst_filename)
            shutil.copy(src_file, dst_file)
            print(f'Copied {src_file} -> {dst_file}')

# 将所有病人图片放到一起并编号 OCTA
def process_data_OCTA():
    src_root = './octa-500/OCTA'
    dst_dir = './octa-500/OCTA_all'     # 目标目录
    os.makedirs(dst_dir, exist_ok=True)

    for dirname in os.listdir(src_root):
        dirpath = os.path.join(src_root, dirname)
        if not os.path.isdir(dirpath):
            continue
        # 获取该目录下所有bmp图片，按数字顺序排序（假设文件名为1.bmp、2.bmp、…）
        bmp_files = [f for f in os.listdir(dirpath) if f.lower().endswith('.bmp')]
        # 提取数字并排序
        def get_num(filename):
            return int(os.path.splitext(filename)[0]) if os.path.splitext(filename)[0].isdigit() else float('inf')
        bmp_files = sorted(bmp_files, key=get_num)
        for idx, bmp in enumerate(bmp_files, 1):  # 从1开始编号
            src_file = os.path.join(dirpath, bmp)
            dst_filename = f'{dirname}{str(idx).zfill(3)}.bmp'
            dst_file = os.path.join(dst_dir, dst_filename)
            shutil.copy(src_file, dst_file)
            print(f'Copied {src_file} -> {dst_file}')

def copy_bmp_files(src_dir, dst_dir, start_num, end_num):
    """
    拷贝从 start_num 到 end_num 的bmp文件（如10001001.bmp到10449304.bmp）
    从 src_dir 到 dst_dir
    """
    os.makedirs(dst_dir, exist_ok=True)
    for num in range(start_num, end_num + 1):
        filename = f"{num}.bmp"
        src_path = os.path.join(src_dir, filename)
        dst_path = os.path.join(dst_dir, filename)
        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)
            print(f"Copied {src_path} -> {dst_path}")
        else:
            print(f"File not found: {src_path}")

# 随机从训练集中选择若干，减少数据规模
def select(OCT_DIR = './octa-500/train/OCT_6mm',
           OCTA_DIR = './octa-500/train/OCTA_6mm',
           OCT_SELECTED_DIR = './octa-500/train/OCT_6mm_selected',
           OCTA_SELECTED_DIR = './octa-500/train/OCTA_6mm_selected',
           NUM_SELECT = 20000):

    # 创建目标文件夹
    os.makedirs(OCT_SELECTED_DIR, exist_ok=True)
    os.makedirs(OCTA_SELECTED_DIR, exist_ok=True)

    # 获取所有图片文件名（假定都是图片且一一对应）
    oct_files = sorted(os.listdir(OCT_DIR))
    octa_files = sorted(os.listdir(OCTA_DIR))

    # 过滤出共同文件名（确保一一对应）
    common_files = list(set(oct_files) & set(octa_files))
    common_files.sort()

    if len(common_files) < NUM_SELECT:
        raise ValueError(f"图片数量不足，共有{len(common_files)}张，要求{NUM_SELECT}张。")

    # 随机选取
    selected_files = random.sample(common_files, NUM_SELECT)

    for fname in tqdm(selected_files, desc="Copying images"):
        shutil.copy(os.path.join(OCT_DIR, fname), os.path.join(OCT_SELECTED_DIR, fname))
        shutil.copy(os.path.join(OCTA_DIR, fname), os.path.join(OCTA_SELECTED_DIR, fname))

    print(f"已成功随机选取 {NUM_SELECT} 张图片，并分别复制到指定目录。")

if __name__ == '__main__':
    select()