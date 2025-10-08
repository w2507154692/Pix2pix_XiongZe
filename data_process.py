import os
import shutil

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

if __name__ == '__main__':
    copy_bmp_files(
        src_dir='./octa-500/OCT_all',
        dst_dir='./octa-500/train/OCT',
        start_num=10001001,
        end_num=10449304
    )
    copy_bmp_files(
        src_dir='./octa-500/OCTA_all',
        dst_dir='./octa-500/train/OCTA',
        start_num=10001001,
        end_num=10449304
    )
    copy_bmp_files(
        src_dir='./octa-500/OCT_all',
        dst_dir='./octa-500/validate/OCT',
        start_num=10450001,
        end_num=10500304
    )
    copy_bmp_files(
        src_dir='./octa-500/OCTA_all',
        dst_dir='./octa-500/validate/OCTA',
        start_num=10450001,
        end_num=10500304
    )