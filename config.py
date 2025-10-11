import torch

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DISC_LEARNING_RATE = 4e-5
GEN_LEARNING_RATE = 2e-4
BATCH_SIZE = 8
NUM_WORKERS = 2
IMAGE_SIZE = 256
L1_LAMBDA = 100
NUM_EPOCHS = 10
LOAD_MODEL = True
SAVE_MODEL = True
CHECKPOINT_DISC = 'disc.pth.tar'
CHECKPOINT_GEN = 'gen.pth.tar'
CHECKPOINT_LOAD_EPOCH = 10 # 测试时要加载的第几个epoch的权重
CHECKPOINT_LOAD = f'{CHECKPOINT_LOAD_EPOCH-1}_gen.pth.tar' # 测试时要加载的权重文件名