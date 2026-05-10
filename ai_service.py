# Mẫu code để Thuý gửi cho Hồng Loan (Backend)
import torch
import cv2
import numpy as np
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import io
import base64

# Load model 1 lần duy nhất khi khởi động server cho nhẹ
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.efficientnet_b4(weights=None)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
model.load_state_dict(torch.load('best_efficientnet_b4.pth', map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

target_layers = [model.features[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_and_generate_heatmap(image_bytes):
    """
    Hàm này Loan sẽ gọi khi API nhận được ảnh từ Frontend
    """
    # 1. Đọc ảnh
    img_pil = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
    
    # 2. Dự đoán bệnh
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
        
    class_names = ['Bình thường', 'Viêm phổi']
    result_text = class_names[predicted.item()]
    conf_score = round(confidence.item() * 100, 2)

    # 3. Chạy Grad-CAM tạo ảnh Heatmap
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    img_cv = cv2.resize(img_cv, (384, 384))
    img_cv_float = np.float32(img_cv) / 255
    
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
    visualization = show_cam_on_image(img_cv_float, grayscale_cam, use_rgb=True)
    
    # 4. Mã hoá ảnh thành Base64 để trả về cho Frontend
    img_bgr = cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.png', img_bgr)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return {
        "diagnosis": result_text,
        "confidence": conf_score,
        "heatmap_base64": img_base64
    }