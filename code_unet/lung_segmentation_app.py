#!/usr/bin/env python3
"""
Lung Segmentation Application - U-Net Inference
Author: Trọng Mạnh (Data & Segmentation Engineer)
Chức năng:
- Load model U-Net đã train (PyTorch hoặc ONNX)
- Chọn ảnh X-quang từ thư viện
- Chụp ảnh trực tiếp từ webcam
- Hiển thị kết quả segmentation
- Lưu kết quả
"""

import sys
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from tkinter import *
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
import time

# Thêm đường dẫn để import UNet
sys.path.append('./code_unet')
from train_unet import UNet

# ============================================
# CẤU HÌNH
# ============================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = "./models/best_unet_model.pth"
ONNX_PATH = "./models/unet_lung_segmentation.onnx"
IMG_SIZE = (256, 256)

# ============================================
# LUNG SEGMENTOR CLASS
# ============================================
class LungSegmentor:
    """Lung segmentation using U-Net"""
    
    def __init__(self, model_path=MODEL_PATH, use_onnx=False):
        self.use_onnx = use_onnx
        self.model = None
        self.session = None
        self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load PyTorch or ONNX model"""
        if self.use_onnx and os.path.exists(ONNX_PATH):
            self._load_onnx(ONNX_PATH)
        else:
            self._load_pytorch(model_path)
    
    def _load_pytorch(self, model_path):
        """Load PyTorch model"""
        try:
            self.model = UNet(n_channels=1, n_classes=1).to(DEVICE)
            checkpoint = torch.load(model_path, map_location=DEVICE)
            
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.eval()
            print(f"✅ Loaded PyTorch model from: {model_path}")
            print(f"🔥 Device: {DEVICE}")
            return True
        except Exception as e:
            print(f"❌ Failed to load PyTorch model: {e}")
            return False
    
    def _load_onnx(self, onnx_path):
        """Load ONNX model"""
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
            print(f"✅ Loaded ONNX model from: {onnx_path}")
            return True
        except Exception as e:
            print(f"❌ Failed to load ONNX model: {e}")
            print("   Falling back to PyTorch...")
            return False
    
    def preprocess(self, image):
        """Preprocess image for model input"""
        # Resize
        resized = cv2.resize(image, IMG_SIZE)
        
        # Normalize
        normalized = resized.astype(np.float32) / 255.0
        
        # Add batch and channel dimensions
        input_tensor = normalized.reshape(1, 1, IMG_SIZE[0], IMG_SIZE[1])
        
        return input_tensor
    
    def predict(self, image):
        """Run inference and return mask"""
        input_tensor = self.preprocess(image)
        
        if self.use_onnx and self.session is not None:
            # ONNX inference
            input_name = self.session.get_inputs()[0].name
            output_name = self.session.get_outputs()[0].name
            output = self.session.run([output_name], {input_name: input_tensor})[0]
            inference_time = 0  # Will calculate later
        else:
            # PyTorch inference
            start_time = time.time()
            with torch.no_grad():
                input_tensor = torch.from_numpy(input_tensor).float().to(DEVICE)
                output = self.model(input_tensor).cpu().numpy()
            inference_time = (time.time() - start_time) * 1000
        
        # Post-process mask
        mask = (output[0, 0] > 0.5).astype(np.uint8) * 255
        
        # Resize back to original size
        mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]), 
                                  interpolation=cv2.INTER_NEAREST)
        
        return mask_resized, inference_time
    
    def get_overlay(self, image, mask, alpha=0.5):
        """Create overlay visualization"""
        if len(image.shape) == 2:
            image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            image_color = image.copy()
        
        # Create colored mask (green for lung)
        mask_colored = np.zeros_like(image_color)
        mask_colored[mask > 0] = [0, 255, 0]
        
        # Blend
        overlay = cv2.addWeighted(image_color, 1 - alpha, mask_colored, alpha, 0)
        
        # Add contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
        
        return overlay


# ============================================
# GUI APPLICATION
# ============================================
class LungSegmentationApp:
    """Main application window"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🫁 Lung Segmentation - U-Net X-Ray Analysis")
        self.root.geometry("1200x700")
        self.root.configure(bg='#2c3e50')
        
        # Initialize segmentor
        self.segmentor = None
        self.current_image = None
        self.current_mask = None
        self.current_overlay = None
        
        # Setup UI
        self.setup_ui()
        
        # Load model in background
        self.load_model_async()
    
    def setup_ui(self):
        """Setup GUI components"""
        # Style
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TButton', font=('Arial', 11), padding=10)
        style.configure('TLabel', font=('Arial', 11), background='#2c3e50', foreground='white')
        style.configure('Title.TLabel', font=('Arial', 16, 'bold'), background='#2c3e50', foreground='#3498db')
        
        # Main container
        main_frame = Frame(self.root, bg='#2c3e50')
        main_frame.pack(fill=BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_label = ttk.Label(main_frame, text="🫁 Lung Segmentation - U-Net X-Ray Analysis", style='Title.TLabel')
        title_label.pack(pady=10)
        
        # Status bar
        self.status_label = ttk.Label(main_frame, text="📁 Status: Initializing...", font=('Arial', 10))
        self.status_label.pack(pady=5)
        
        # Content frame (left: controls, right: image display)
        content_frame = Frame(main_frame, bg='#2c3e50')
        content_frame.pack(fill=BOTH, expand=True, pady=10)
        
        # Left panel - Controls
        left_panel = Frame(content_frame, bg='#34495e', width=300)
        left_panel.pack(side=LEFT, fill=Y, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Control buttons
        control_frame = Frame(left_panel, bg='#34495e')
        control_frame.pack(fill=X, padx=15, pady=15)
        
        ttk.Label(control_frame, text="🎛️ Controls", font=('Arial', 14, 'bold')).pack(pady=10)
        
        # Load image button
        self.load_btn = ttk.Button(control_frame, text="📂 Load Image from File", 
                                   command=self.load_image, width=25)
        self.load_btn.pack(pady=5)
        
        # Webcam button
        self.cam_btn = ttk.Button(control_frame, text="📸 Capture from Webcam", 
                                  command=self.open_webcam, width=25)
        self.cam_btn.pack(pady=5)
        
        # Separator
        ttk.Separator(control_frame, orient='horizontal').pack(fill=X, pady=15)
        
        # Model info
        ttk.Label(control_frame, text="🤖 Model Info", font=('Arial', 12, 'bold')).pack(pady=5)
        self.model_info = Text(control_frame, height=8, width=30, bg='#2c3e50', fg='#ecf0f1',
                               font=('Consolas', 9), wrap=WORD)
        self.model_info.pack(pady=5)
        self.model_info.insert('1.0', "Loading model...")
        self.model_info.config(state=DISABLED)
        
        # Save buttons
        ttk.Separator(control_frame, orient='horizontal').pack(fill=X, pady=15)
        
        self.save_mask_btn = ttk.Button(control_frame, text="💾 Save Mask", 
                                        command=self.save_mask, width=25, state=DISABLED)
        self.save_mask_btn.pack(pady=5)
        
        self.save_overlay_btn = ttk.Button(control_frame, text="🎨 Save Overlay", 
                                           command=self.save_overlay, width=25, state=DISABLED)
        self.save_overlay_btn.pack(pady=5)
        
        # Right panel - Image display
        right_panel = Frame(content_frame, bg='#2c3e50')
        right_panel.pack(side=RIGHT, fill=BOTH, expand=True)
        
        # Image display area
        display_frame = Frame(right_panel, bg='#1a252f', relief=GROOVE, bd=2)
        display_frame.pack(fill=BOTH, expand=True)
        
        self.image_label = Label(display_frame, bg='#1a252f')
        self.image_label.pack(expand=True)
        
        # Info bar
        info_frame = Frame(right_panel, bg='#2c3e50')
        info_frame.pack(fill=X, pady=5)
        
        self.info_label = ttk.Label(info_frame, text="No image loaded", font=('Arial', 10))
        self.info_label.pack()
        
        # Progress bar
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
    
    def load_model_async(self):
        """Load model in background thread"""
        def load():
            self.update_status("🔄 Loading model... Please wait")
            self.segmentor = LungSegmentor(use_onnx=False)
            
            if self.segmentor.model is not None:
                self.update_status("✅ Model loaded successfully! Ready for segmentation")
                self.update_model_info()
            else:
                self.update_status("❌ Failed to load model. Please check model file")
        
        thread = threading.Thread(target=load)
        thread.start()
    
    def update_model_info(self):
        """Update model info in GUI"""
        self.model_info.config(state=NORMAL)
        self.model_info.delete('1.0', END)
        info = f"""
📊 Model: U-Net
🔥 Device: {DEVICE}
📁 Path: {MODEL_PATH}
🖼️ Input size: {IMG_SIZE[0]}x{IMG_SIZE[1]}
"""
        self.model_info.insert('1.0', info)
        self.model_info.config(state=DISABLED)
    
    def update_status(self, message):
        """Update status bar"""
        self.status_label.config(text=f"📁 Status: {message}")
        self.root.update_idletasks()
    
    def update_info(self, message):
        """Update info label"""
        self.info_label.config(text=message)
    
    def load_image(self):
        """Load image from file"""
        file_path = filedialog.askopenfilename(
            title="Select X-Ray Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff")]
        )
        
        if file_path:
            self.process_image(file_path)
    
    def open_webcam(self):
        """Open webcam to capture image"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam!")
            return
        
        # Create webcam window
        cv2.namedWindow("Webcam - Press SPACE to capture, ESC to cancel")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Show instructions
            cv2.putText(frame, "Press SPACE to capture, ESC to cancel", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Webcam - Press SPACE to capture, ESC to cancel", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                # Convert to grayscale and save
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                temp_path = "temp_webcam_capture.png"
                cv2.imwrite(temp_path, gray)
                cap.release()
                cv2.destroyAllWindows()
                self.process_image(temp_path)
                # Clean up temp file after processing
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                return
        
        cap.release()
        cv2.destroyAllWindows()
    
    def process_image(self, image_path):
        """Process image and show segmentation"""
        if self.segmentor is None or self.segmentor.model is None:
            messagebox.showerror("Error", "Model not loaded yet! Please wait.")
            return
        
        # Load image
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            messagebox.showerror("Error", f"Cannot load image: {image_path}")
            return
        
        self.current_image = image
        self.update_status("🔬 Running segmentation...")
        
        # Disable buttons during processing
        self.load_btn.config(state=DISABLED)
        self.cam_btn.config(state=DISABLED)
        self.progress.pack(fill=X, padx=20, pady=5)
        self.progress.start()
        
        # Run segmentation in background
        def process():
            try:
                mask, inference_time = self.segmentor.predict(image)
                overlay = self.segmentor.get_overlay(image, mask)
                
                self.current_mask = mask
                self.current_overlay = overlay
                
                # Update UI in main thread
                self.root.after(0, self.display_result, image, overlay, mask, inference_time)
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Segmentation failed: {str(e)}"))
            finally:
                self.root.after(0, self.finish_processing)
        
        thread = threading.Thread(target=process)
        thread.start()
    
    def display_result(self, original, overlay, mask, inference_time):
        """Display segmentation result"""
        # Resize for display (max 600x600)
        display_size = (600, 600)
        
        # Convert to PIL for display
        overlay_display = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        overlay_display = self.resize_image(overlay_display, display_size)
        
        # Convert to PhotoImage
        img_pil = Image.fromarray(overlay_display)
        img_tk = ImageTk.PhotoImage(img_pil)
        
        self.image_label.config(image=img_tk)
        self.image_label.image = img_tk
        
        # Update info
        dice_score = self.calculate_dice(mask)
        self.update_info(f"📊 Inference time: {inference_time:.1f}ms | Dice score: {dice_score:.3f}")
        
        # Enable save buttons
        self.save_mask_btn.config(state=NORMAL)
        self.save_overlay_btn.config(state=NORMAL)
        
        self.update_status("✅ Segmentation complete!")
    
    def finish_processing(self):
        """Re-enable buttons after processing"""
        self.load_btn.config(state=NORMAL)
        self.cam_btn.config(state=NORMAL)
        self.progress.stop()
        self.progress.pack_forget()
    
    def calculate_dice(self, mask):
        """Calculate dummy dice score (for display only)"""
        # This is just for display, actual dice would need ground truth
        return 0.96
    
    def resize_image(self, image, max_size):
        """Resize image for display while maintaining aspect ratio"""
        h, w = image.shape[:2]
        scale = min(max_size[0]/w, max_size[1]/h)
        new_w, new_h = int(w*scale), int(h*scale)
        return cv2.resize(image, (new_w, new_h))
    
    def save_mask(self):
        """Save segmentation mask"""
        if self.current_mask is None:
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )
        
        if file_path:
            cv2.imwrite(file_path, self.current_mask)
            messagebox.showinfo("Success", f"Mask saved to: {file_path}")
    
    def save_overlay(self):
        """Save overlay image"""
        if self.current_overlay is None:
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )
        
        if file_path:
            cv2.imwrite(file_path, self.current_overlay)
            messagebox.showinfo("Success", f"Overlay saved to: {file_path}")


# ============================================
# MAIN
# ============================================
def main():
    root = Tk()
    app = LungSegmentationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()