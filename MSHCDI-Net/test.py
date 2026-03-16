import numpy as np
import os
import cv2
import torch
from torch.nn import functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from model import umer
from model import UNet


def split_image_into_patches(img, patch_size, overlap_size):
    patches = []
    positions = []

    for i in range(0, img.shape[0], overlap_size):
        for j in range(0, img.shape[1], overlap_size):
            patch = np.ones((patch_size, patch_size, 3)) * 114
            real_i_end = min(i + patch_size, img.shape[0])
            real_j_end = min(j + patch_size, img.shape[1])

            patch[0:real_i_end - i, 0:real_j_end - j, :] = img[i:real_i_end, j:real_j_end, :]

            patches.append(patch)
            positions.append((i, j, real_i_end - i, real_j_end - j))

    return patches, positions

def create_weight_matrix(patch_size, overlap_size):
    weight_matrix = np.ones((patch_size, patch_size), dtype=np.float32)
    for i in range(patch_size):
        for j in range(patch_size):
            weight_matrix[i, j] = min(i + 1, patch_size - i, j + 1, patch_size - j, overlap_size) / overlap_size
    return weight_matrix

def reconstruct_image_from_patches(patches, positions, image_shape, patch_size, overlap_size):
    reconstructed_image = np.zeros(image_shape, dtype=np.float32)
    weight_image = np.zeros(image_shape[:2], dtype=np.float32)
    weight_matrix = create_weight_matrix(patch_size, overlap_size)

    for patch, (i, j, height, width) in zip(patches, positions):
        # 对于补丁的每个部分应用计算的权重矩阵
        reconstructed_image[i:i + height, j:j + width, :] += patch[:height, :width, :] * weight_matrix[:height, :width, np.newaxis]
        weight_image[i:i + height, j:j + width] += weight_matrix[:height, :width]

    # 处理 weight_image，为零的地方设定为1，避免除以零
    weight_image[weight_image == 0] = 1

    # 使用权重矩阵进行重建，确保重建图像的质量
    reconstructed_image /= np.expand_dims(weight_image, axis=2)

    # 归一化至 0-255 范围内
    reconstructed_image = np.clip(reconstructed_image, 0, 255)

    return reconstructed_image.astype(np.uint8)


def process_folder(input_folder, gt_folder, output_folder, patch_size, overlap_size, model, device):
    psnr_values = []
    ssim_values = []
    patch_output_folder = os.path.join(output_folder, "patches")
    model_output_folder = os.path.join(output_folder, "model_outputs")

    # 创建文件夹以保存补丁和模型输出图像
    os.makedirs(patch_output_folder, exist_ok=True)
    os.makedirs(model_output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(input_folder, filename)

            # 修改GT图像的文件名
            gt_filename = filename.replace('Low', 'normal')
            gt_img_path = os.path.join(gt_folder, gt_filename)

            if not os.path.exists(gt_img_path):
                print(f"GT image does not exist: {gt_img_path}")
                continue

            img = cv2.imread(img_path)
            gt_img = cv2.imread(gt_img_path)

            if img is None:
                print(f"Failed to read image: {img_path}")
                continue
            if gt_img is None:
                print(f"Failed to read GT image: {gt_img_path}")
                continue

            patches, positions = split_image_into_patches(img, patch_size, overlap_size)

            processed_patches = []
            for idx, patch in enumerate(patches):
                patch_tensor = torch.tensor(np.transpose(patch, (2, 0, 1)) / 255.0, dtype=torch.float32).unsqueeze(
                    0).to(device)
                with torch.no_grad():
                    output = model(patch_tensor)
                processed_patch = output.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255.0

                processed_patches.append(processed_patch)

                # 保存原始补丁
                cv2.imwrite(os.path.join(patch_output_folder, f"{filename}_patch_{idx}.png"), patch.astype(np.uint8))
                # 保存经过模型处理后的补丁
                cv2.imwrite(os.path.join(model_output_folder, f"{filename}_output_patch_{idx}.png"),
                            np.clip(processed_patch, 0, 255).astype(np.uint8))

            reconstructed_image = reconstruct_image_from_patches(processed_patches, positions, img.shape, patch_size,
                                                                 overlap_size)
            reconstructed_image = np.clip(reconstructed_image, 0, 255).astype(np.uint8)

            # 计算 PSNR 和 SSIM
            min_dim = min(gt_img.shape[0], gt_img.shape[1])
            win_size = 3  # 固定 win_size 为 7
            win_size = min(max(3, win_size), min_dim if min_dim % 2 == 1 else min_dim - 1)

            if win_size % 2 == 0:
                win_size -= 1

            try:
                psnr = peak_signal_noise_ratio(gt_img, reconstructed_image)
                ssim = structural_similarity(gt_img, reconstructed_image, multichannel=True, win_size=win_size)
            except ValueError as e:
                print(f"Error calculating PSNR or SSIM for {filename}: {e}")
                continue

            print(f"Image: {filename}, PSNR: {psnr}, SSIM: {ssim}")
            psnr_values.append(psnr)
            ssim_values.append(ssim)

            output_image_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_image_path, reconstructed_image)

    if psnr_values and ssim_values:
        avg_psnr = np.mean(psnr_values)
        avg_ssim = np.mean(ssim_values)
        print(f"Average PSNR: {avg_psnr}, Average SSIM: {avg_ssim}")
    else:
        print("No valid PSNR and SSIM values were calculated.")


# 示例参数和模型设置
# input_folder = r"C:\Users\13101\Desktop\LOL-v2\lolv1\eval15\low"
# gt_folder = r"C:\Users\13101\Desktop\LOL-v2\lolv1\eval15\high"
# output_folder = r"model17_result_4.30_169lun_syn"
input_folder = "Real_captured/Test/Low"
gt_folder = "Real_captured/Test/Normal"
output_folder = r"lolv1"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

patch_size = 256
overlap_size = 200

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = umer(UNet()).to(device)
model.load_state_dict(torch.load(r"umer_low_light_enhancement_epoch_15.pth", map_location=device))
model.eval()

process_folder(input_folder, gt_folder, output_folder, patch_size, overlap_size, model, device)