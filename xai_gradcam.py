import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image

# ================= CẤU HÌNH =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 2 # Phải khớp với lúc train
MODEL_PATH = 'models/best_efficientnet_b4.pth'

# BẠN THAY ĐƯỜNG DẪN NÀY THÀNH 1 TẤM ẢNH X-QUANG VIÊM PHỔI BẤT KỲ ĐỂ TEST NHA
IMAGE_PATH = '/content/drive/MyDrive/DL/dataset.train_model_AI_EfficientNet/val/PNEUMONIA/person1946_bacteria_4874.jpeg'

# ================= 1. LOAD MODEL =================
model = models.efficientnet_b4(weights=None) # Không cần load lại weights ImageNet
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# Xác định layer cuối cùng để trích xuất đặc trưng (Feature Map) cho Grad-CAM
target_layers = [model.features[-1]]

# ================= 2. TIỀN XỬ LÝ ẢNH ĐẦU VÀO =================
transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

img_pil = Image.open(IMAGE_PATH).convert('RGB')
input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

# Tạo bản sao của ảnh gốc để vẽ Heatmap đè lên (Cần chuẩn hóa về mảng numpy float32 [0, 1])
img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
img_cv = cv2.resize(img_cv, (384, 384))
img_cv_float = np.float32(img_cv) / 255

# ================= 3. KHỞI TẠO VÀ CHẠY GRAD-CAM =================
# Khởi tạo thuật toán
cam = GradCAM(model=model, target_layers=target_layers)

# targets=None nghĩa là nó sẽ tự động focus vào class mà AI dự đoán khả năng cao nhất
grayscale_cam = cam(input_tensor=input_tensor, targets=None)
grayscale_cam = grayscale_cam[0, :] # Lấy ảnh đầu tiên trong batch

# Phủ Heatmap lên ảnh gốc (dùng hệ màu phổ biến của Y tế)
visualization = show_cam_on_image(img_cv_float, grayscale_cam, use_rgb=True)

# ================= 4. HIỂN THỊ KẾT QUẢ =================
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(img_cv[:,:,::-1]) # Convert BGR to RGB để hiển thị đúng màu
plt.title('Ảnh X-Quang Gốc')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(visualization)
plt.title('Bản đồ nhiệt Grad-CAM (Vùng Bệnh)')
plt.axis('off')

# Nếu muốn lưu thẳng ra file để gửi cho Frontend (Hồng Loan / Đức Huy) ghép vào web:
# cv2.imwrite('heatmap_output.jpg', cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))

plt.tight_layout()
plt.savefig('heatmap_result.png')
print("Đã lưu bản đồ nhiệt thành công! Hãy kiểm tra file heatmap_result.png")