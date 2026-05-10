#!/usr/bin/env python3
"""
Export U-Net to ONNX for Real-time Inference - FIXED
Author: Trọng Mạnh (Data & Segmentation Engineer)
"""

import torch
import onnx
import onnxruntime as ort
import numpy as np
import cv2
from pathlib import Path
import argparse
import time
import sys

# Thêm đường dẫn để import UNet từ train_unet
sys.path.append('./code_unet')
from train_unet import UNet


def export_to_onnx(model_path, output_path, input_size=(256, 256)):
    """
    Export PyTorch model to ONNX format - FIXED
    """
    print("\n" + "="*60)
    print("🚀 EXPORTING U-NET TO ONNX")
    print("="*60)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(n_channels=1, n_classes=1).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Loaded model from: {model_path}")
    print(f"📁 Model Dice Score: {checkpoint.get('best_val_dice', 'N/A')}")
    
    # Create dummy input với kích thước CỐ ĐỊNH
    dummy_input = torch.randn(1, 1, input_size[0], input_size[1]).to(device)
    
    # Export to ONNX - KHÔNG dùng dynamic axes để tránh lỗi
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        # BỎ dynamic axes để fix lỗi
        dynamic_axes=None
    )
    
    print(f"✅ Exported to ONNX: {output_path}")
    
    # Verify ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX model verification passed!")
    
    return onnx_model


def benchmark_onnx(onnx_path, num_runs=100):
    """
    Benchmark ONNX model inference speed
    """
    print("\n" + "="*60)
    print("⚡ BENCHMARKING ONNX INFERENCE")
    print("="*60)
    
    # Create ONNX Runtime session
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    
    # Create dummy input
    dummy_input = np.random.randn(1, 1, 256, 256).astype(np.float32)
    
    # Warmup
    for _ in range(10):
        session.run(['output'], {'input': dummy_input})
    
    # Benchmark
    start_time = time.time()
    for _ in range(num_runs):
        session.run(['output'], {'input': dummy_input})
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs * 1000  # milliseconds
    fps = 1000 / avg_time
    
    print(f"📊 ONNX Runtime Benchmark:")
    print(f"   Runs: {num_runs}")
    print(f"   Average inference time: {avg_time:.2f} ms")
    print(f"   FPS (theoretical): {fps:.1f} fps")
    
    if avg_time < 50:
        print(f"   ✅ Real-time capable! (< 50ms)")
    else:
        print(f"   ⚠️ Not yet real-time (needs optimization)")
    
    return avg_time, fps


def test_inference_with_image(onnx_path, image_path, output_path):
    """
    Test ONNX inference with a real image
    """
    print("\n" + "="*60)
    print("🖼️ TESTING ONNX WITH REAL IMAGE")
    print("="*60)
    
    # Load and preprocess image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"❌ Cannot read image: {image_path}")
        return
    
    original_size = image.shape
    image_resized = cv2.resize(image, (256, 256))
    image_normalized = image_resized.astype(np.float32) / 255.0
    image_input = image_normalized.reshape(1, 1, 256, 256)
    
    # Run inference
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    start_time = time.time()
    output = session.run(['output'], {'input': image_input})[0]
    inference_time = (time.time() - start_time) * 1000
    
    # Post-process mask
    mask = (output[0, 0] > 0.5).astype(np.uint8) * 255
    mask_resized = cv2.resize(mask, (original_size[1], original_size[0]), 
                              interpolation=cv2.INTER_NEAREST)
    
    # Save results
    cv2.imwrite(output_path, mask_resized)
    
    # Create overlay
    image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = image_color.copy()
    overlay[mask_resized > 0] = [0, 255, 0]  # Green overlay
    blended = cv2.addWeighted(image_color, 0.7, overlay, 0.3, 0)
    
    overlay_path = output_path.replace('.png', '_overlay.png')
    cv2.imwrite(overlay_path, blended)
    
    print(f"✅ Inference completed!")
    print(f"   Inference time: {inference_time:.2f} ms")
    print(f"   Original image size: {original_size}")
    print(f"   Saved mask to: {output_path}")
    print(f"   Saved overlay to: {overlay_path}")
    
    return mask_resized


def main():
    parser = argparse.ArgumentParser(description='Export U-Net to ONNX')
    parser.add_argument('--model_path', type=str, 
                        default='./models/best_unet_model.pth',
                        help='Path to PyTorch model')
    parser.add_argument('--onnx_path', type=str,
                        default='./models/unet_lung_segmentation.onnx',
                        help='Output ONNX path')
    parser.add_argument('--test_image', type=str, default=None,
                        help='Test with a sample image')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run benchmark')
    parser.add_argument('--input_size', type=int, default=256,
                        help='Input image size (square)')
    
    args = parser.parse_args()
    
    # Export to ONNX
    onnx_model = export_to_onnx(
        args.model_path, 
        args.onnx_path,
        input_size=(args.input_size, args.input_size)
    )
    
    # Benchmark
    if args.benchmark:
        benchmark_onnx(args.onnx_path)
    
    # Test with image
    if args.test_image:
        output_mask = args.test_image.replace('.png', '_segmented.png')
        test_inference_with_image(args.onnx_path, args.test_image, output_mask)
    
    print("\n" + "="*60)
    print("🎉 ONNX EXPORT COMPLETE!")
    print("="*60)
    print(f"📁 ONNX model saved to: {args.onnx_path}")
    print("\n🚀 To use in production:")
    print(f"   import onnxruntime as ort")
    print(f"   session = ort.InferenceSession('{args.onnx_path}')")
    print(f"   output = session.run(['output'], {{'input': image}})")


if __name__ == "__main__":
    main()