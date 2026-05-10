#!/usr/bin/env python3
"""
PREPROCESS + SPLIT DATASET for U-Net - FIXED VERSION
Kết hợp: Tiền xử lý ảnh + Chuẩn hóa mask + Chia train/val/test
Author: Trọng Mạnh (Data & Segmentation Engineer)
"""

import os
import cv2
import random
import shutil
import json
import argparse
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from collections import defaultdict

# ============================================
# CẤU HÌNH
# ============================================
IMG_SIZE = (256, 256)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42


# ============================================
# HÀM KIỂM TRA ĐƯỜNG DẪN
# ============================================
def check_directory(path, description):
    """Kiểm tra thư mục và in thông tin debug"""
    print(f"\n🔍 Kiểm tra {description}:")
    print(f"   Đường dẫn: {path}")
    
    if not os.path.exists(path):
        print(f"   ❌ THƯ MỤC KHÔNG TỒN TẠI!")
        return False
    
    files = os.listdir(path)
    print(f"   ✅ Thư mục tồn tại")
    print(f"   📁 Số lượng file: {len(files)}")
    
    if len(files) > 0:
        print(f"   📄 5 file đầu tiên: {files[:5]}")
    else:
        print(f"   ⚠️ Thư mục TRỐNG!")
    
    return True


def check_file_extensions(path, extensions):
    """Kiểm tra file theo extension"""
    files = os.listdir(path)
    ext_files = [f for f in files if any(f.endswith(ext) for ext in extensions)]
    print(f"   📊 File {extensions}: {len(ext_files)} file")
    return ext_files


# ============================================
# HÀM TIỀN XỬ LÝ
# ============================================
def preprocess_image(img_path, mask_path, img_size=IMG_SIZE):
    """Tiền xử lý một cặp image + mask"""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"   ⚠️ Không đọc được ảnh: {img_path}")
        return None, None
    if mask is None:
        print(f"   ⚠️ Không đọc được mask: {mask_path}")
        return None, None
    
    # Resize
    img_resized = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(mask, img_size, interpolation=cv2.INTER_NEAREST)
    
    # Mask nhị phân
    _, mask_binary = cv2.threshold(mask_resized, 127, 255, cv2.THRESH_BINARY)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_enhanced = clahe.apply(img_resized)
    
    return img_enhanced, mask_binary


def preprocess_and_save_to_temp(src_image_dir, src_mask_dir, temp_dir, img_size=IMG_SIZE):
    """
    Bước 1: Tiền xử lý tất cả ảnh và lưu vào thư mục tạm
    """
    print("\n" + "="*60)
    print("📸 BƯỚC 1: TIỀN XỬ LÝ ẢNH VÀ MASK")
    print("="*60)
    
    # Tạo thư mục tạm
    temp_images_dir = os.path.join(temp_dir, 'images')
    temp_masks_dir = os.path.join(temp_dir, 'masks')
    os.makedirs(temp_images_dir, exist_ok=True)
    os.makedirs(temp_masks_dir, exist_ok=True)
    
    # Lấy danh sách file
    image_files = os.listdir(src_image_dir)
    mask_files = os.listdir(src_mask_dir)
    
    print(f"\n📁 DANH SÁCH FILE TRONG THƯ MỤC:")
    print(f"   Images: {len(image_files)} file")
    print(f"   Masks:  {len(mask_files)} file")
    
    # In ra 10 tên file đầu tiên để kiểm tra
    print(f"\n📄 10 file images đầu tiên:")
    for f in image_files[:10]:
        print(f"   - {f}")
    
    print(f"\n📄 10 file masks đầu tiên:")
    for f in mask_files[:10]:
        print(f"   - {f}")
    
    # Tạo mapping mask (lấy tên gốc KHÔNG có _mask)
    mask_mapping = {}
    for mask_name in mask_files:
        # Xử lý nhiều trường hợp tên file
        base_name = mask_name
        
        # Bỏ _mask
        if '_mask' in mask_name:
            base_name = mask_name.replace('_mask', '')
        # Bỏ .png hoặc .jpg để lấy tên gốc
        for ext in ['.png', '.jpg', '.jpeg']:
            if base_name.endswith(ext):
                base_name = base_name[:-len(ext)]
                break
        
        # Lưu mapping với base_name và extension gốc
        ext = os.path.splitext(mask_name)[1]
        mask_mapping[base_name] = (mask_name, ext)
    
    print(f"\n🔗 Mask mapping (5 cặp đầu):")
    for i, (k, v) in enumerate(list(mask_mapping.items())[:5]):
        print(f"   - {k} -> {v[0]}")
    
    # Tìm các cặp hợp lệ
    valid_pairs = []
    for image_name in image_files:
        # Lấy tên gốc không extension
        base_name = os.path.splitext(image_name)[0]
        
        if base_name in mask_mapping:
            valid_pairs.append((image_name, mask_mapping[base_name][0]))
        else:
            # Thử với lowercase
            if base_name.lower() in mask_mapping:
                valid_pairs.append((image_name, mask_mapping[base_name.lower()][0]))
    
    print(f"\n✅ Tìm thấy {len(valid_pairs)} cặp image-mask hợp lệ")
    
    if len(valid_pairs) == 0:
        print("\n❌ KHÔNG TÌM THẤY CẶP NÀO!")
        print("\n🔧 CÁCH SỬA:")
        print("   1. Kiểm tra tên file image và mask có khớp nhau không?")
        print("   2. Ví dụ: image 'patient001.png' phải có mask 'patient001_mask.png'")
        print("   3. Hoặc mask 'patient001.png' (cùng tên)")
        return [], temp_images_dir, temp_masks_dir
    
    # Xử lý từng cặp
    processed_pairs = []
    success_count = 0
    
    for img_name, mask_name in tqdm(valid_pairs, desc="Đang xử lý"):
        img_src = os.path.join(src_image_dir, img_name)
        mask_src = os.path.join(src_mask_dir, mask_name)
        
        img_processed, mask_processed = preprocess_image(img_src, mask_src, img_size)
        
        if img_processed is None:
            print(f"   ⚠️ Bỏ qua: {img_name}")
            continue
        
        # Lưu vào thư mục tạm
        base_name = os.path.splitext(img_name)[0]
        ext = os.path.splitext(img_name)[1]
        
        img_dest = os.path.join(temp_images_dir, f"{base_name}{ext}")
        mask_dest = os.path.join(temp_masks_dir, f"{base_name}{ext}")
        
        cv2.imwrite(img_dest, img_processed)
        cv2.imwrite(mask_dest, mask_processed)
        
        processed_pairs.append((f"{base_name}{ext}", f"{base_name}{ext}"))
        success_count += 1
    
    print(f"\n✅ Đã tiền xử lý thành công: {success_count}/{len(valid_pairs)} cặp")
    
    return processed_pairs, temp_images_dir, temp_masks_dir


# ============================================
# HÀM CHIA TRAIN/VAL/TEST
# ============================================
def split_dataset(temp_images_dir, temp_masks_dir, output_dir, 
                  train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, 
                  seed=42):
    """
    Bước 2: Chia dữ liệu đã tiền xử lý thành train/val/test
    """
    print("\n" + "="*60)
    print("✂️ BƯỚC 2: CHIA TRAIN/VAL/TEST")
    print("="*60)
    
    # Set random seed
    random.seed(seed)
    
    # Kiểm tra thư mục tạm
    if not os.path.exists(temp_images_dir):
        print(f"❌ Thư mục tạm images không tồn tại: {temp_images_dir}")
        return [], [], []
    
    if not os.path.exists(temp_masks_dir):
        print(f"❌ Thư mục tạm masks không tồn tại: {temp_masks_dir}")
        return [], [], []
    
    # Lấy danh sách file
    image_files = [f for f in os.listdir(temp_images_dir) 
                   if f.endswith(('.png', '.jpg', '.jpeg'))]
    mask_files = [f for f in os.listdir(temp_masks_dir) 
                  if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"\n📁 File trong thư mục tạm:")
    print(f"   Images: {len(image_files)} file")
    print(f"   Masks:  {len(mask_files)} file")
    
    if len(image_files) == 0:
        print(f"\n❌ Thư mục tạm images TRỐNG!")
        print(f"   Đường dẫn: {temp_images_dir}")
        return [], [], []
    
    # Kiểm tra sự tương ứng
    image_names = set(image_files)
    mask_names = set(mask_files)
    common_names = image_names.intersection(mask_names)
    
    print(f"\n🔗 Cặp khớp nhau: {len(common_names)} file")
    
    if len(common_names) == 0:
        print(f"\n❌ Không có cặp nào khớp!")
        print(f"\n📄 Images có nhưng masks không có:")
        missing = list(image_names - mask_names)[:5]
        for f in missing:
            print(f"   - {f}")
        print(f"\n📄 Masks có nhưng images không có:")
        missing = list(mask_names - image_names)[:5]
        for f in missing:
            print(f"   - {f}")
        return [], [], []
    
    # Chuyển thành list và shuffle
    file_list = list(common_names)
    random.shuffle(file_list)
    
    # Tính số lượng
    n_total = len(file_list)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    
    print(f"\n📊 Phân bố dữ liệu:")
    print(f"   - Tổng số: {n_total}")
    print(f"   - Train: {n_train} ({train_ratio*100:.0f}%)")
    print(f"   - Val:   {n_val} ({val_ratio*100:.0f}%)")
    print(f"   - Test:  {n_test} ({test_ratio*100:.0f}%)")
    
    # Chia
    train_files = file_list[:n_train]
    val_files = file_list[n_train:n_train + n_val]
    test_files = file_list[n_train + n_val:]
    
    # Tạo cấu trúc thư mục đích
    splits = ['train', 'val', 'test']
    for split in splits:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'masks'), exist_ok=True)
    
    # Copy files
    def copy_files(file_list, split_name):
        for fname in tqdm(file_list, desc=f"Copy {split_name}"):
            src_img = os.path.join(temp_images_dir, fname)
            src_mask = os.path.join(temp_masks_dir, fname)
            dst_img = os.path.join(output_dir, split_name, 'images', fname)
            dst_mask = os.path.join(output_dir, split_name, 'masks', fname)
            
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_mask, dst_mask)
    
    copy_files(train_files, 'train')
    copy_files(val_files, 'val')
    copy_files(test_files, 'test')
    
    # Lưu báo cáo
    report = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'image_size': IMG_SIZE,
            'train_ratio': train_ratio,
            'val_ratio': val_ratio,
            'test_ratio': test_ratio,
            'seed': seed
        },
        'statistics': {
            'total_pairs': n_total,
            'train': n_train,
            'val': n_val,
            'test': n_test
        },
        'files': {
            'train': train_files[:10],
            'val': val_files[:10],
            'test': test_files[:10]
        }
    }
    
    report_path = os.path.join(output_dir, 'split_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Đã lưu báo cáo tại: {report_path}")
    
    return train_files, val_files, test_files


# ============================================
# HÀM IN BÁO CÁO TỔNG KẾT
# ============================================
def print_summary(output_dir, stats):
    """In báo cáo tổng kết"""
    print("\n" + "="*60)
    print("🎉 HOÀN TẤT! DATASET ĐÃ SẴN SÀNG CHO U-NET")
    print("="*60)
    
    print(f"\n📁 Cấu trúc thư mục output:")
    print(f"{output_dir}/")
    print(f"├── train/")
    print(f"│   ├── images/   # {stats['train']} ảnh đã tiền xử lý")
    print(f"│   └── masks/    # {stats['train']} mask nhị phân")
    print(f"├── val/")
    print(f"│   ├── images/   # {stats['val']} ảnh đã tiền xử lý")
    print(f"│   └── masks/    # {stats['val']} mask nhị phân")
    print(f"├── test/")
    print(f"│   ├── images/   # {stats['test']} ảnh đã tiền xử lý")
    print(f"│   └── masks/    # {stats['test']} mask nhị phân")
    print(f"└── split_report.json")
    
    print("\n🚀 ĐỂ TRAIN U-NET, dùng:")
    print(f"   train_images_dir = '{output_dir}/train/images'")
    print(f"   train_masks_dir  = '{output_dir}/train/masks'")
    print(f"   val_images_dir   = '{output_dir}/val/images'")
    print(f"   val_masks_dir    = '{output_dir}/val/masks'")
    
    print("\n" + "="*60)


# ============================================
# HÀM MAIN
# ============================================
def main():
    parser = argparse.ArgumentParser(description='Preprocess and Split Dataset for U-Net')
    
    parser.add_argument('--src_images', type=str, 
                        default='./dataset.root_unet/images',
                        help='Thư mục chứa ảnh gốc')
    parser.add_argument('--src_masks', type=str,
                        default='./dataset.root_unet/masks',
                        help='Thư mục chứa mask gốc')
    parser.add_argument('--output_dir', type=str,
                        default='./dataset.train_unet',
                        help='Thư mục output')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='Tỷ lệ train')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Tỷ lệ validation')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='Tỷ lệ test')
    parser.add_argument('--img_size', type=str, default='256,256',
                        help='Kích thước ảnh')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    global IMG_SIZE
    IMG_SIZE = tuple(map(int, args.img_size.split(',')))
    
    temp_dir = './temp_preprocessed'
    
    print("\n" + "="*60)
    print("🔍 KIỂM TRA ĐƯỜNG DẪN ĐẦU VÀO")
    print("="*60)
    
    # Kiểm tra thư mục input
    check_directory(args.src_images, "thư mục IMAGES")
    check_directory(args.src_masks, "thư mục MASKS")
    
    # Kiểm tra file extensions
    if os.path.exists(args.src_images):
        images = check_file_extensions(args.src_images, ['.png', '.jpg', '.jpeg'])
        print(f"   🖼️ Ảnh hợp lệ: {len(images)} file")
    
    if os.path.exists(args.src_masks):
        masks = check_file_extensions(args.src_masks, ['.png', '.jpg', '.jpeg'])
        print(f"   🎭 Mask hợp lệ: {len(masks)} file")
    
    # Bước 1: Tiền xử lý
    processed_pairs, temp_images_dir, temp_masks_dir = preprocess_and_save_to_temp(
        src_image_dir=args.src_images,
        src_mask_dir=args.src_masks,
        temp_dir=temp_dir,
        img_size=IMG_SIZE
    )
    
    if len(processed_pairs) == 0:
        print("\n❌ KHÔNG CÓ DỮ LIỆU ĐỂ XỬ LÝ!")
        print("\n🔧 KIỂM TRA LẠI:")
        print("   1. Thư mục images có chứa file .png, .jpg không?")
        print("   2. Thư mục masks có chứa file .png, .jpg không?")
        print("   3. Tên file image và mask có khớp nhau không?")
        print("      (Ví dụ: image 'patient1.png' -> mask 'patient1_mask.png')")
        return
    
    # Bước 2: Chia dataset
    train_files, val_files, test_files = split_dataset(
        temp_images_dir=temp_images_dir,
        temp_masks_dir=temp_masks_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )
    
    if len(train_files) == 0 and len(val_files) == 0 and len(test_files) == 0:
        print("\n❌ KHÔNG THỂ CHIA DATASET!")
        return
    
    # Báo cáo
    stats = {
        'total_pairs': len(train_files) + len(val_files) + len(test_files),
        'train': len(train_files),
        'val': len(val_files),
        'test': len(test_files)
    }
    
    # Dọn dẹp thư mục tạm
    import shutil
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        print(f"\n🧹 Đã xóa thư mục tạm: {temp_dir}")
    
    print_summary(args.output_dir, stats)


if __name__ == "__main__":
    main()