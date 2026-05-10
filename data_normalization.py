#!/usr/bin/env python3
"""
Extract Only Lung Region from X-Ray Images using Trained U-Net
Author: Trọng Mạnh (Data & Segmentation Engineer)
"""

import os
import sys
import cv2
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import argparse
import shutil
from datetime import datetime
import json  # ĐÃ THÊM

# Thêm đường dẫn để import UNet
sys.path.append('./code_unet')
from train_unet import UNet

# ============================================
# CẤU HÌNH
# ============================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔥 Using device: {DEVICE}")

# Đường dẫn - ANH CÓ THỂ SỬA THEO CẤU TRÚC THỰC TẾ
MODEL_PATH = "./models/unet_model.pth"

# CẤU TRÚC 1: dataset.root_model_AI/train/NORMAL/...
INPUT_DIR = "./dataset.root_model_AI"

# CẤU TRÚC 2: NẾU dataset có dạng khác, ANH THỬ dùng cái này
# INPUT_DIR = "./dataset.train_unet"  # Sau khi đã chia train/val/test

OUTPUT_DIR = "./dataset.train_model_AI_EfficientNet"  # Nơi lưu ảnh đã tách vùng phổi

IMG_SIZE = (256, 256)
THRESHOLD = 0.5


# ============================================
# HÀM LOAD MODEL
# ============================================
def load_model(model_path):
    """Load trained U-Net model"""
    try:
        model = UNet(n_channels=1, n_classes=1).to(DEVICE)
        checkpoint = torch.load(model_path, map_location=DEVICE)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        print(f"✅ Loaded model from: {model_path}")
        
        if 'best_val_dice' in checkpoint:
            print(f"📊 Model Dice Score: {checkpoint['best_val_dice']:.4f}")
        
        return model
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None


# ============================================
# HÀM TÁCH VÙNG PHỔI
# ============================================
def extract_lung_region(model, image_path):
    """Tách riêng vùng phổi từ ảnh X-quang"""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None, 0
    
    original_h, original_w = image.shape
    
    # Preprocess
    image_resized = cv2.resize(image, IMG_SIZE)
    image_normalized = image_resized.astype(np.float32) / 255.0
    input_tensor = image_normalized.reshape(1, 1, IMG_SIZE[0], IMG_SIZE[1])
    input_tensor = torch.from_numpy(input_tensor).float().to(DEVICE)
    
    # Inference
    import time
    start_time = time.time()
    with torch.no_grad():
        output = model(input_tensor).cpu().numpy()
    inference_time = (time.time() - start_time) * 1000
    
    # Get mask
    mask = (output[0, 0] > THRESHOLD).astype(np.uint8) * 255
    
    # Resize mask to original size
    mask_resized = cv2.resize(mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    
    # Extract lung region
    lung_region = image.copy()
    lung_region[mask_resized == 0] = 0
    
    return lung_region, inference_time


# ============================================
# KIỂM TRA CẤU TRÚC THƯ MỤC
# ============================================
def check_directory_structure(input_dir):
    """Kiểm tra và in ra cấu trúc thư mục"""
    print("\n🔍 Checking directory structure:")
    print(f"   Input: {input_dir}")
    
    if not os.path.exists(input_dir):
        print(f"   ❌ Directory does not exist!")
        return None
    
    # Liệt kê các thư mục con
    subdirs = os.listdir(input_dir)
    print(f"   📁 Subdirectories: {subdirs}")
    
    # Kiểm tra từng cấu trúc khả thi
    possible_structures = []
    
    # Cấu trúc 1: train/NORMAL/...
    if os.path.exists(os.path.join(input_dir, 'train')):
        possible_structures.append('train/val/test split')
    
    # Cấu trúc 2: images/train/...
    if os.path.exists(os.path.join(input_dir, 'images')):
        possible_structures.append('images/masks split')
    
    # Cấu trúc 3: NORMAL/... (flat)
    if os.path.exists(os.path.join(input_dir, 'NORMAL')):
        possible_structures.append('flat structure (no split)')
    
    print(f"   🔧 Detected structure: {possible_structures if possible_structures else 'Unknown'}")
    
    return possible_structures


# ============================================
# XỬ LÝ TOÀN BỘ DATASET
# ============================================
def process_dataset(model, input_dir, output_dir):
    """Process entire dataset"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    stats = {
        'total_images': 0,
        'processed': 0,
        'failed': 0,
        'total_time': 0
    }
    
    splits = ['train', 'val', 'test']
    classes = ['NORMAL', 'PNEUMONIA']
    
    # Tạo thư mục output
    for split in splits:
        for cls in classes:
            (output_path / split / cls).mkdir(parents=True, exist_ok=True)
    
    # Tìm tất cả ảnh trong input
    all_images = []
    
    # Cấu trúc 1: input_dir/train/NORMAL/...
    for split in splits:
        for cls in classes:
            img_dir = input_path / split / cls
            if img_dir.exists():
                images = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg"))
                for img in images:
                    all_images.append((img, split, cls))
                print(f"✅ Found {len(images)} images in {split}/{cls}")
            else:
                print(f"⚠️ Not found: {split}/{cls}")
    
    # Nếu không tìm thấy, thử cấu trúc 2: input_dir/images/train/NORMAL/...
    if len(all_images) == 0:
        print("\n🔄 Trying alternative structure: images/train/NORMAL/...")
        for split in splits:
            for cls in classes:
                img_dir = input_path / 'images' / split / cls
                if img_dir.exists():
                    images = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg"))
                    for img in images:
                        all_images.append((img, split, cls))
                    print(f"✅ Found {len(images)} images in images/{split}/{cls}")
    
    # Nếu vẫn không tìm thấy, thử cấu trúc 3: input_dir/NORMAL/... (không split)
    if len(all_images) == 0:
        print("\n🔄 Trying flat structure: NORMAL/... (will split 70/15/15)")
        for cls in classes:
            img_dir = input_path / cls
            if img_dir.exists():
                images = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg"))
                # Split manually
                n = len(images)
                n_train = int(n * 0.7)
                n_val = int(n * 0.15)
                
                for i, img in enumerate(images):
                    if i < n_train:
                        split = 'train'
                    elif i < n_train + n_val:
                        split = 'val'
                    else:
                        split = 'test'
                    all_images.append((img, split, cls))
                print(f"✅ Found {len(images)} images in {cls} (auto-split)")
    
    stats['total_images'] = len(all_images)
    
    if stats['total_images'] == 0:
        print("\n❌ No images found! Please check:")
        print("   1. Dataset path is correct")
        print("   2. Folder structure is: train/NORMAL/, train/PNEUMONIA/, etc.")
        print("   3. Or images/train/NORMAL/, images/train/PNEUMONIA/, etc.")
        return stats
    
    print(f"\n📁 Total images found: {stats['total_images']}")
    print("="*60 + "\n")
    
    # Xử lý từng ảnh
    for img_path, split, cls in tqdm(all_images, desc="Extracting lungs"):
        try:
            lung_region, inference_time = extract_lung_region(model, img_path)
            
            if lung_region is not None:
                output_img_path = output_path / split / cls / img_path.name
                cv2.imwrite(str(output_img_path), lung_region)
                
                stats['processed'] += 1
                stats['total_time'] += inference_time
            else:
                stats['failed'] += 1
                
        except Exception as e:
            stats['failed'] += 1
            print(f"❌ Error: {img_path.name} - {e}")
    
    return stats


# ============================================
# TẠO BÁO CÁO
# ============================================
def create_report(output_dir, stats):
    """Tạo báo cáo JSON"""
    report = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'model_path': MODEL_PATH,
            'input_dir': str(INPUT_DIR),
            'output_dir': str(OUTPUT_DIR),
            'image_size': IMG_SIZE,
            'threshold': THRESHOLD,
            'device': str(DEVICE)
        },
        'statistics': stats
    }
    
    report_path = Path(output_dir) / 'extraction_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 Report saved to: {report_path}")


# ============================================
# IN KẾT QUẢ
# ============================================
def print_summary(output_dir, stats):
    """In báo cáo tóm tắt"""
    print("\n" + "="*60)
    print("📊 EXTRACTION SUMMARY")
    print("="*60)
    print(f"✅ Successfully processed: {stats['processed']}")
    print(f"❌ Failed: {stats['failed']}")
    print(f"📁 Total images: {stats['total_images']}")
    
    if stats['processed'] > 0:
        avg_time = stats['total_time'] / stats['processed']
        print(f"⏱️ Average inference time: {avg_time:.2f} ms")
        print(f"⚡ FPS: {1000/avg_time:.1f} fps")
    
    print(f"\n📁 Lung-only images saved to: {output_dir}")
    print("="*60)
    
    # In cấu trúc output
    print("\n📁 Output structure:")
    output_path = Path(output_dir)
    for split in ['train', 'val', 'test']:
        print(f"   {output_dir}/{split}/")
        for cls in ['NORMAL', 'PNEUMONIA']:
            out_dir = output_path / split / cls
            if out_dir.exists():
                count = len(list(out_dir.glob("*.png")) + list(out_dir.glob("*.jpg")))
                print(f"      ├── {cls}/ ({count} images)")


# ============================================
# MAIN
# ============================================
def main():
    parser = argparse.ArgumentParser(description='Extract Lung Region from X-Ray Images')
    parser.add_argument('--model', type=str, default=MODEL_PATH)
    parser.add_argument('--input', type=str, default=INPUT_DIR)
    parser.add_argument('--output', type=str, default=OUTPUT_DIR)
    parser.add_argument('--threshold', type=float, default=0.5)
    
    args = parser.parse_args()
    
    # Update global threshold
    global THRESHOLD
    THRESHOLD = args.threshold
    
    # Kiểm tra cấu trúc thư mục
    check_directory_structure(args.input)
    
    # Load model
    model = load_model(args.model)
    if model is None:
        return
    
    # Process dataset
    stats = process_dataset(model, args.input, args.output)
    
    # Create report and summary
    if stats['total_images'] > 0:
        create_report(args.output, stats)
        print_summary(args.output, stats)
    else:
        print("\n❌ No images processed! Please check:")
        print("   1. Dataset path is correct")
        print(f"   2. Current input path: {args.input}")
        print("   3. Expected structure: train/NORMAL/, train/PNEUMONIA/, etc.")


if __name__ == "__main__":
    main()