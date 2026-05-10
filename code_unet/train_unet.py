#!/usr/bin/env python3
"""
U-Net Training for Lung Segmentation - Medical Grade (NO TORCHVISION)
Author: Trọng Mạnh (Data & Segmentation Engineer)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # THÊM DÒNG NÀY
from pathlib import Path
import json
import argparse
from datetime import datetime
import cv2
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CẤU HÌNH
# ============================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔥 Using device: {DEVICE}")

# Hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 8
NUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
IMAGE_SIZE = (256, 256)

# Paths
DATA_DIR = "./dataset.train_unet"
MODEL_DIR = "./models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================
# 1. U-NET ARCHITECTURE
# ============================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
        
        self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                                     diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=1, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)
    
    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        
        if self.n_classes == 1:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=1)


# ============================================
# 2. DATASET LOADER (NO TORCHVISION)
# ============================================
class LungDataset(Dataset):
    def __init__(self, images_dir, masks_dir):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        
        self.images = sorted([f for f in self.images_dir.glob("*.png")] + 
                              [f for f in self.images_dir.glob("*.jpg")] +
                              [f for f in self.images_dir.glob("*.jpeg")])
        
        self.valid_pairs = []
        for img_path in self.images:
            mask_path = self.masks_dir / img_path.name
            if mask_path.exists():
                self.valid_pairs.append((img_path, mask_path))
        
        print(f"📁 Loaded {len(self.valid_pairs)} image-mask pairs from {images_dir}")
    
    def __len__(self):
        return len(self.valid_pairs)
    
    def __getitem__(self, idx):
        img_path, mask_path = self.valid_pairs[idx]
        
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)
        
        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)
        
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).float()
        
        return image, mask


# ============================================
# 3. LOSS FUNCTIONS
# ============================================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class CombinedLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
    
    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def dice_score(pred, target, threshold=0.5):
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum()
    dice = (2. * intersection) / (pred_binary.sum() + target.sum() + 1e-6)
    return dice.item()


def iou_score(pred, target, threshold=0.5):
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum() - intersection
    iou = intersection / (union + 1e-6)
    return iou.item()


# ============================================
# 4. TRAINING FUNCTIONS
# ============================================
class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_dice = 0
    
    for images, masks in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_dice += dice_score(outputs, masks)
    
    return total_loss / len(dataloader), total_dice / len(dataloader)


def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_dice = 0
    total_iou = 0
    
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Validation", leave=False):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            total_loss += loss.item()
            total_dice += dice_score(outputs, masks)
            total_iou += iou_score(outputs, masks)
    
    return (total_loss / len(dataloader), 
            total_dice / len(dataloader),
            total_iou / len(dataloader))


def plot_training_history(history, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history['train_dice'], label='Train Dice', marker='o', linewidth=2)
    axes[1].plot(history['val_dice'], label='Val Dice', marker='s', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Dice Score')
    axes[1].set_title('Dice Score (Higher is better)')
    axes[1].legend()
    axes[1].grid(True)
    
    axes[2].plot(history['val_iou'], label='Val IoU', marker='s', color='green', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('IoU')
    axes[2].set_title('IoU (Intersection over Union)')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"📊 Saved training plot to {save_path}")


# ============================================
# 5. MAIN
# ============================================
def main():
    parser = argparse.ArgumentParser(description='Train U-Net for Lung Segmentation')
    parser.add_argument('--data_dir', type=str, default=DATA_DIR)
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("🚀 U-NET TRAINING FOR LUNG SEGMENTATION")
    print("="*60)
    print(f"🔥 Device: {DEVICE}")
    print(f"📁 Data directory: {args.data_dir}")
    print(f"📁 Epochs: {args.epochs}")
    print(f"📁 Batch size: {args.batch_size}")
    print(f"📁 Learning rate: {args.lr}")
    print("="*60)
    
    # Check data
    if not os.path.exists(os.path.join(args.data_dir, 'train', 'images')):
        print(f"❌ Data directory not found: {args.data_dir}")
        print("   Please run preprocess_and_split_unet_fixed.py first!")
        return
    
    # Create datasets
    train_dataset = LungDataset(
        images_dir=os.path.join(args.data_dir, 'train', 'images'),
        masks_dir=os.path.join(args.data_dir, 'train', 'masks')
    )
    
    val_dataset = LungDataset(
        images_dir=os.path.join(args.data_dir, 'val', 'images'),
        masks_dir=os.path.join(args.data_dir, 'val', 'masks')
    )
    
    test_dataset = LungDataset(
        images_dir=os.path.join(args.data_dir, 'test', 'images'),
        masks_dir=os.path.join(args.data_dir, 'test', 'masks')
    )
    
    if len(train_dataset) == 0:
        print("❌ No training data found!")
        return
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                            shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                             shuffle=False, num_workers=0, pin_memory=True)
    
    # Model
    model = UNet(n_channels=1, n_classes=1).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n📊 Model Statistics:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE)
    
    # History
    history = {
        'train_loss': [], 'train_dice': [],
        'val_loss': [], 'val_dice': [], 'val_iou': []
    }
    
    best_val_dice = 0
    
    print("\n🎯 Starting training...")
    print("="*60)
    
    for epoch in range(args.epochs):
        print(f"\n📚 Epoch {epoch+1}/{args.epochs}")
        print("-"*40)
        
        train_loss, train_dice = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_dice, val_iou = validate_epoch(model, val_loader, criterion, DEVICE)
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        history['val_iou'].append(val_iou)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"✅ Train Loss: {train_loss:.4f} | Dice: {train_dice:.4f}")
        print(f"✅ Val Loss: {val_loss:.4f} | Dice: {val_dice:.4f} | IoU: {val_iou:.4f}")
        print(f"📉 Learning Rate: {current_lr:.6f}")
        
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_dice': best_val_dice,
            }, os.path.join(MODEL_DIR, 'best_unet_model.pth'))
            print(f"💾 Saved best model with Dice: {best_val_dice:.4f}")
        
        if early_stopping(val_loss):
            print(f"🛑 Early stopping at epoch {epoch+1}")
            break
    
    # Test best model
    best_model_path = os.path.join(MODEL_DIR, 'best_unet_model.pth')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\n" + "="*60)
    print("🧪 TESTING BEST MODEL")
    print("="*60)
    
    test_loss, test_dice, test_iou = validate_epoch(model, test_loader, criterion, DEVICE)
    print(f"📊 Test Results:")
    print(f"   Loss: {test_loss:.4f}")
    print(f"   Dice Score: {test_dice:.4f} ({test_dice*100:.2f}%)")
    print(f"   IoU: {test_iou:.4f} ({test_iou*100:.2f}%)")
    
    # Save plots
    plot_training_history(history, os.path.join(MODEL_DIR, 'training_history.png'))
    
    # Save report
    report = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'epochs': len(history['train_loss']),
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'device': str(DEVICE)
        },
        'final_metrics': {
            'test_dice': test_dice,
            'test_iou': test_iou,
            'best_val_dice': best_val_dice
        }
    }
    
    with open(os.path.join(MODEL_DIR, 'training_report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    
    print("\n✅ TRAINING COMPLETE!")
    print(f"📁 Best model: {MODEL_DIR}/best_unet_model.pth")
    print(f"📊 Training plot: {MODEL_DIR}/training_history.png")


if __name__ == "__main__":
    main()