import torch
import torch.nn as nn
import numpy as np
import logging
import sys
import os
import model
#from init_weights import init_weight
import utils
import shutil
import natsort
from options.train_options import TrainOptions
from tqdm import tqdm
from prefetch_generator import BackgroundGenerator
import BatchDataReader
import scipy.io as io
import cv2
from torchsummary import summary
torch.backends.cudnn.benchmark = False

def train_net(net,device):
    #train setting
    val_num = opt.val_ids[1] - opt.val_ids[0]
    DATA_SIZE = opt.data_size
    best_valid_miou=0
    save_loss=[]
    model_save_path = os.path.join(opt.saveroot, 'check_points')
    best_model_save_path = os.path.join(opt.saveroot, 'best_model')
    # Read Data
    print("Start Setup dataset reader")
    train_dataset = BatchDataReader.CubeDataset(opt.dataroot, opt.train_ids,opt.data_size,opt.modality_filename,opt.label_filename,is_dataaug=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=4)
    valid_dataset = BatchDataReader.CubeDataset(opt.dataroot, opt.val_ids, opt.data_size, opt.modality_filename,opt.label_filename,is_dataaug=False)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=4)
    # Setting Optimizer
    if opt.optimizer == 'SGD':
        optimizer = torch.optim.SGD(net.parameters(), opt.lr, momentum=0.9, weight_decay=1e-6)
    elif opt.optimizer == 'Adam':
        optimizer = torch.optim.Adam(net.parameters(), opt.lr, betas=(0.9, 0.99))
    elif opt.optimizer == 'RMS':
        optimizer = torch.optim.RMSprop(net.parameters(), opt.lr, weight_decay=1e-8)
    #Setting Loss
    Loss_CE = nn.CrossEntropyLoss()
    Loss_DSC= utils.DiceLoss()
    #Start train

    for epoch in range(1, opt.num_epochs + 1):
        net.train()
        pbar = tqdm(enumerate(BackgroundGenerator(train_loader)), total=len(train_loader))
        for itr, (train_images, train_annotations,cubename) in pbar:
            train_images =train_images.to(device=device, dtype=torch.float32)
            train_annotations = train_annotations.to(device=device, dtype=torch.long)
            patch_times=int(opt.data_size[1]/opt.train_size[1]*opt.data_size[2]/opt.train_size[2])
            for i in range(patch_times):
                train_images_patch, train_annotations_patch = utils.get_patch_random(train_images, train_annotations, opt.data_size, opt.train_size)
                pred= net(train_images_patch)
                loss = Loss_CE(pred,train_annotations_patch)+0.6*Loss_DSC(pred, train_annotations_patch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                save_loss.append(loss.item())
            #print(loss.item())
        #Start Val
        with torch.no_grad():
            #Save model
            torch.save(net.module.state_dict(),os.path.join(model_save_path,f'{epoch}.pth'))
            logging.info(f'Checkpoint {epoch} saved !')
            #Calculate validation mIOU
            val_miou_sum = 0
            net.eval()
            pbar = tqdm(enumerate(BackgroundGenerator(valid_loader)), total=len(valid_loader))
            for itr, (test_images, test_annotations,cubename) in pbar:
                result = np.zeros((DATA_SIZE[1], DATA_SIZE[2]))
                test_images = test_images.to(device=device, dtype=torch.float32)
                test_annotations = np.squeeze(test_annotations).cpu().detach().numpy()
                pred = utils.split_test(test_images,net,opt.data_size, opt.train_size,opt.n_classes)
                #pred = net(test_images)
                pred_argmax = torch.argmax(pred, dim=1)
                result[:, :] = pred_argmax[0, 0, :, :].cpu().detach().numpy()
                val_miou_sum+= utils.cal_miou(result,test_annotations)
            val_miou=val_miou_sum/val_num
            print("Step:{}, Valid_mIoU:{}".format(epoch,val_miou))
            #save best model
            if val_miou > best_valid_miou:
                temp = '{:.6f}'.format(val_miou)
                os.mkdir(os.path.join(best_model_save_path,temp))
                temp2= f'{epoch}.pth'
                shutil.copy(os.path.join(model_save_path,temp2),os.path.join(best_model_save_path,temp,temp2))
                model_names = natsort.natsorted(os.listdir(best_model_save_path))
                if len(model_names) == 4:
                    shutil.rmtree(os.path.join(best_model_save_path,model_names[0]))
                best_valid_miou = val_miou
    io.savemat(os.path.join(opt.saveroot, 'loss.mat'),{'loss':save_loss})

if __name__ == '__main__':
    #setting logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    #loading options
    opt = TrainOptions().parse()
    #setting GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')
    #loading network
    if opt.method=='IPN':
        net = model.IPN(in_channels=opt.in_channels, n_classes=opt.n_classes)
    if opt.method=='IPNV2':
        net = model.IPNV2(in_channels=opt.in_channels, n_classes=opt.n_classes)
    #net.apply(model.init_weight)
    net=torch.nn.DataParallel(net,[0,1]).cuda()
    #summary(net, (1,128,128,128), opt.batch_size)
    #load trained model
    if opt.load:
        net.load_state_dict(
            torch.load(opt.load, map_location=device)
        )
        logging.info(f'Model loaded from {opt.load}')
    #input the model into GPU
    #net.to(device=device)
    try:
        train_net(net=net,device=device)
    except KeyboardInterrupt:
        torch.save(net.state_dict(), 'INTERRUPTED.pth')
        logging.info('Saved interrupt')
        try:
            sys.exit(0)
        except SystemExit:
            os._exit(0)




