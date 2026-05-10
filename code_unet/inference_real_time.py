#!/usr/bin/env python3
"""
Real-time Lung Segmentation with ONNX
Author: Trọng Mạnh (Data & Segmentation Engineer)
"""

import cv2
import numpy as np
import onnxruntime as ort
import time
from pathlib import Path
import argparse


class LungSegmentor:
    """Real-time lung segmentation using ONNX model"""
    
    def __init__(self, model_path, input_size=(256, 256), threshold=0.5):
        self.input_size = input_size
        self.threshold = threshold
        
        # Load ONNX model
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        print(f"✅ Loaded ONNX model from: {model_path}")
        
        # Get input/output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        # FPS calculation
        self.fps = 0
        self.frame_count = 0
        self.last_time = time.time()
    
    def preprocess(self, image):
        """Preprocess image for model input"""
        # Resize
        resized = cv2.resize(image, self.input_size)
        
        # Convert to float32 and normalize
        if len(resized.shape) == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized
        
        normalized = gray.astype(np.float32) / 255.0
        
        # Add batch and channel dimensions: (H, W) -> (1, 1, H, W)
        input_tensor = normalized.reshape(1, 1, self.input_size[1], self.input_size[0])
        
        return input_tensor
    
    def predict(self, image):
        """Run inference and return mask"""
        # Preprocess
        input_tensor = self.preprocess(image)
        
        # Run inference
        start_time = time.time()
        output = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        inference_time = (time.time() - start_time) * 1000
        
        # Postprocess mask
        mask = (output[0, 0] > self.threshold).astype(np.uint8) * 255
        
        # Resize back to original size
        mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]), 
                                  interpolation=cv2.INTER_NEAREST)
        
        return mask_resized, inference_time
    
    def visualize(self, image, mask, alpha=0.5):
        """Create overlay visualization"""
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Create colored mask
        mask_colored = np.zeros_like(image)
        mask_colored[mask > 0] = [0, 255, 0]  # Green for lung
        
        # Blend
        overlay = cv2.addWeighted(image, 1 - alpha, mask_colored, alpha, 0)
        
        # Add contour for better visualization
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
        
        return overlay
    
    def update_fps(self):
        """Calculate and update FPS"""
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.last_time >= 1.0:
            self.fps = self.frame_count
            self.frame_count = 0
            self.last_time = current_time
        
        return self.fps
    
    def run_webcam(self, camera_id=0):
        """Run real-time segmentation on webcam feed"""
        print("\n" + "="*60)
        print("🎥 REAL-TIME LUNG SEGMENTATION")
        print("="*60)
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        print("Press 't' to toggle overlay")
        print("="*60)
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("❌ Cannot open webcam!")
            return
        
        show_overlay = True
        save_counter = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            mask, inference_time = self.predict(frame)
            
            # Update FPS
            fps = self.update_fps()
            
            # Visualize
            if show_overlay:
                display = self.visualize(frame, mask)
            else:
                display = frame.copy()
            
            # Add info text
            cv2.putText(display, f"FPS: {fps}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(display, f"Inf: {inference_time:.1f}ms", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show instruction
            cv2.putText(display, "Press 'q' to quit | 's' to save | 't' for overlay", 
                       (10, display.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show result
            cv2.imshow('Lung Segmentation - Real-time', display)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_counter += 1
                cv2.imwrite(f'saved_frame_{save_counter}.png', display)
                cv2.imwrite(f'saved_mask_{save_counter}.png', mask)
                print(f"💾 Saved frame {save_counter}")
            elif key == ord('t'):
                show_overlay = not show_overlay
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Stopped real-time segmentation")
    
    def run_on_image(self, image_path, output_path=None):
        """Run segmentation on a single image"""
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            print(f"❌ Cannot read image: {image_path}")
            return
        
        mask, inference_time = self.predict(image)
        overlay = self.visualize(image, mask)
        
        if output_path is None:
            output_path = image_path.replace('.', '_segmented.')
        
        cv2.imwrite(output_path, overlay)
        cv2.imwrite(output_path.replace('.png', '_mask.png'), mask)
        
        print(f"✅ Segmentation complete!")
        print(f"   Inference time: {inference_time:.2f} ms")
        print(f"   Saved to: {output_path}")
        
        return mask, overlay


def main():
    parser = argparse.ArgumentParser(description='Real-time Lung Segmentation')
    parser.add_argument('--model', type=str, 
                        default='./models/unet_lung_segmentation.onnx',
                        help='Path to ONNX model')
    parser.add_argument('--source', type=str, default='webcam',
                        help='Source: "webcam" or path to image')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Segmentation threshold')
    
    args = parser.parse_args()
    
    # Initialize segmentor
    segmentor = LungSegmentor(args.model, threshold=args.threshold)
    
    # Run
    if args.source == 'webcam':
        segmentor.run_webcam()
    else:
        segmentor.run_on_image(args.source)


if __name__ == "__main__":
    main()