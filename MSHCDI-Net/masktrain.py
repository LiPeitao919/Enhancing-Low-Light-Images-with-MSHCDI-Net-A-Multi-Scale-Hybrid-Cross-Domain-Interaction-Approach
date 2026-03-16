
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from PIL import Image
import torch.nn as nn
import torch.optim as optim
from model import umer
from model import UNet
from torchmetrics.image import StructuralSimilarityIndexMeasure
from tqdm import tqdm
import time
import cv2
import numpy as np
import torchvision.transforms.functional as TF
import random
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchinfo import summary
import math
from torch.optim.lr_scheduler import _LRScheduler

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

baseDir = r'mask_150'
save_dir = './vgg'
os.makedirs(save_dir, exist_ok=True)


class CosineAnnealingRestartCyclicLR(_LRScheduler):
    def __init__(self, optimizer, periods, restart_weights=(1,), eta_mins=(0,), last_epoch=-1):
        self.periods = periods
        self.restart_weights = restart_weights
        self.eta_mins = eta_mins
        assert len(self.periods) == len(
            self.restart_weights), 'periods and restart_weights should have the same length.'
        self.cumulative_period = [sum(self.periods[0:i + 1]) for i in range(0, len(self.periods))]
        super(CosineAnnealingRestartCyclicLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        idx = self.get_position_from_periods(self.last_epoch, self.cumulative_period)
        current_weight = self.restart_weights[idx]
        nearest_restart = 0 if idx == 0 else self.cumulative_period[idx - 1]
        current_period = self.periods[idx]
        eta_min = self.eta_mins[idx]

        return [
            eta_min + current_weight * 0.5 * (base_lr - eta_min) *
            (1 + math.cos(math.pi * (
                    (self.last_epoch - nearest_restart) / current_period)))
            for base_lr in self.base_lrs
        ]

    def get_position_from_periods(self, epoch, cumulative_period):
        for i, period in enumerate(cumulative_period):
            if epoch < period:
                return i
        return len(cumulative_period) - 1  # Default to the last period if over the range


class Read_data(Dataset):
    def __init__(self, file_list, low_light_path, gt_path, mask_path, augmentation=True):
        self.file_list = file_list
        self.low_light_path = low_light_path
        self.gt_path = gt_path
        self.mask_path = mask_path
        self.augmentation = augmentation

    def __getitem__(self, index):
        low_img_name = self.file_list[index]
        gt_img_name = low_img_name.replace("low", "normal")
        mask_img_name = low_img_name.replace("low", "mask")
        # gt_img_name = low_img_name
        # mask_img_name = low_img_name
        idx, deg_img, gt_img, mask_img = self.readImages(low_img_name, gt_img_name, mask_img_name)

        if self.augmentation:
            deg_img, gt_img, mask_img = self.random_flip(deg_img, gt_img, mask_img)
            deg_img, gt_img, mask_img = self.random_rotate(deg_img, gt_img, mask_img)

        deg_img_tensor = torch.tensor(np.array(deg_img).transpose(2, 0, 1) / 255.0, dtype=torch.float32)
        gt_img_tensor = torch.tensor(np.array(gt_img).transpose(2, 0, 1) / 255.0, dtype=torch.float32)
        mask_img_tensor = torch.tensor(np.array(mask_img) / 255.0, dtype=torch.float32).unsqueeze(0)  # 变成1xHxW

        return idx, deg_img_tensor, gt_img_tensor, mask_img_tensor

    def __len__(self):
        return len(self.file_list)

    def random_flip(self, deg_img, gt_img, mask_img):
        if random.random() > 0.5:
            deg_img = TF.hflip(deg_img)
            gt_img = TF.hflip(gt_img)
            mask_img = TF.hflip(mask_img)
        if random.random() > 0.5:
            deg_img = TF.vflip(deg_img)
            gt_img = TF.vflip(gt_img)
            mask_img = TF.vflip(mask_img)
        return deg_img, gt_img, mask_img

    def random_rotate(self, deg_img, gt_img, mask_img):
        if random.random() > 0.5:
            direction = random.choice([1, -1])
            angle = 90 * direction
            deg_img = TF.rotate(deg_img, angle)
            gt_img = TF.rotate(gt_img, angle)
            mask_img = TF.rotate(mask_img, angle)
        return deg_img, gt_img, mask_img

    def readImages(self, low_img_name, gt_img_name, mask_img_name):
        url_deg = os.path.join(baseDir, self.low_light_path, low_img_name)
        url_gt = os.path.join(baseDir, self.gt_path, gt_img_name)
        url_mask = os.path.join(baseDir, self.mask_path, mask_img_name)

        try:
            # 使用 PIL 来加载图像
            deg_img = Image.open(url_deg).convert('RGB')
            gt_img = Image.open(url_gt).convert('RGB')
            mask_img = Image.open(url_mask).convert('L')  # 确保mask是单通道图像
        except Exception as e:
            raise FileNotFoundError(
                f"One of the images could not be read: {url_deg} or {url_gt} or {url_mask}\nError: {e}")

        return low_img_name, deg_img, gt_img, mask_img


def calculate_psnr(output, target, max_value=1.0):
    mse_loss = nn.functional.mse_loss(output, target)
    psnr = 10 * torch.log10(max_value ** 2 / (mse_loss + 1e-10))
    return psnr


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        # loss = torch.sum(torch.sqrt(diff * diff + self.eps))
        loss = torch.mean(torch.sqrt(diff * diff + self.eps))
        return loss


# VGG 损失函数
class VGGLoss(nn.Module):
    def __init__(self):
        super(VGGLoss, self).__init__()
        vgg_pretrained_features = models.vgg19(pretrained=True).features
        self.vgg = vgg_pretrained_features[:35].to(device)
        # self.criterion = nn.L1Loss(reduction='sum')
        self.criterion = nn.L1Loss(reduction='mean')

    def forward(self, x, y):
        x_vgg = self.vgg(x)
        y_vgg = self.vgg(y)
        loss = self.criterion(x_vgg, y_vgg.detach())
        return loss


def loadData_sets():
    data_tr = os.listdir(os.path.join(baseDir, 'Train/Low'))
    np.random.shuffle(data_tr)
    data_va = os.listdir(os.path.join(baseDir, 'Test/Low'))
    np.random.shuffle(data_va)

    data_train = Read_data(data_tr, 'Train/Low', 'Train/Normal', 'Train/Mask', augmentation=True)
    data_valid = Read_data(data_va, 'Test/Low', 'Test/Normal', 'Test/Mask', augmentation=False)

    return data_train, data_valid


data_train, data_valid = loadData_sets()
train_loader = DataLoader(data_train, batch_size=4, shuffle=True, num_workers=8, pin_memory=True)
val_loader = DataLoader(data_valid, batch_size=4, shuffle=False, num_workers=8, pin_memory=True)

# 定义UNet模型
unet_model = UNet().to(device)

model = umer(unet_model).to(device)
# umer_model_path = r"umer_low_light_enhancement_epoch_30_pre.pth"
model = umer(unet_model).to(device)
# model.load_state_dict(torch.load(umer_model_path, map_location=device))

summary(model, (1, 3, 224, 224))
optimizer = optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.99), eps=1e-08, weight_decay=0.001, amsgrad=False)
periods = [100, 100, 100]
restart_weights = [1, 0.4, 0.1]
eta_mins = [5e-5, 1e-5, 1e-6]
batches_per_epoch = len(train_loader)
periods_in_batches = [p * batches_per_epoch for p in periods]
scheduler = CosineAnnealingRestartCyclicLR(optimizer, periods=periods_in_batches, restart_weights=restart_weights,
                                           eta_mins=eta_mins)
ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

l_pix_w = 1.0
cri_pix = CharbonnierLoss().to(device)
cri_vgg = VGGLoss().to(device)



def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0

    for _, deg_img, gt_img, mask_img in tqdm(dataloader, desc="Training UMER", leave=False):
        deg_img = deg_img.to(device)
        gt_img = gt_img.to(device)
        mask_img = mask_img.to(device)
        optimizer.zero_grad()

        output = model(deg_img)
        valid_region = (mask_img > 0).float()


        if valid_region.sum() == 0:
            print("Warning: Empty mask!")
            continue


        l_pix = l_pix_w * cri_pix(output * valid_region, gt_img * valid_region)
        l_vgg = l_pix_w * cri_vgg(output * valid_region, gt_img * valid_region) * 1.0
        # l_final = l_pix + l_vgg
        l_final = l_pix

        l_final.backward()
        optimizer.step()
        scheduler.step()

        total_loss += l_final.item()

    avg_loss = total_loss / len(dataloader)
    return avg_loss


def validate_model(model, dataloader, device):
    model.eval()
    total_loss = 0
    total_psnr = 0
    total_ssim = 0

    with torch.no_grad():
        for _, deg_img, gt_img, mask_img in tqdm(dataloader, desc="Validating", leave=False):
            deg_img = deg_img.to(device)
            gt_img = gt_img.to(device)
            mask_img = mask_img.to(device)

            output = model(deg_img)


            l_pix = l_pix_w * cri_pix(output * mask_img, gt_img * mask_img)


            l_vgg = l_pix_w * cri_vgg(output * mask_img, gt_img * mask_img) * 1.0


            l_final = l_pix + l_vgg
            # l_final = l_pix

            total_loss += l_final.item()
            total_psnr += calculate_psnr(output * mask_img, gt_img * mask_img).item()
            total_ssim += ssim_metric(output * mask_img, gt_img * mask_img).item()

    avg_loss = total_loss / len(dataloader)
    avg_psnr = total_psnr / len(dataloader)
    avg_ssim = total_ssim / len(dataloader)

    print(f"Validation Results: Loss: {avg_loss:.4f}, PSNR: {avg_psnr:.4f}, SSIM: {avg_ssim:.4f}")

    return avg_loss, avg_psnr, avg_ssim


# 开始训练UMER
num_epochs = 300
best_val_loss = float('inf')
for epoch in range(num_epochs):
    start_time = time.time()
    epoch_loss = train_epoch(model, train_loader, optimizer, device)

    current_lr = optimizer.param_groups[0]['lr']
    print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.4f}, Learning Rate: {current_lr:.6f}")
    if (epoch + 1) % 5 == 0:
        val_loss, val_psnr, val_ssim = validate_model(model, val_loader, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, 'umer_best_val_loss.pth'))
            print(f"Best model saved with validation loss: {best_val_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}, PSNR: {val_psnr:.4f}, SSIM: {val_ssim:.4f}")

        torch.save(model.state_dict(), os.path.join(save_dir, f'umer_low_light_enhancement_epoch_{epoch + 1}.pth'))

    end_time = time.time()
    epoch_time = end_time - start_time
    print(f"Epoch [{epoch + 1}/{num_epochs}] completed in {epoch_time:.2f} seconds")

    torch.cuda.empty_cache()


torch.save(model.state_dict(), os.path.join(save_dir, 'umer_low_light_enhancement.pth'))

