"""
Cấu hình chung cho Backend API.
"""
import os
from pydantic import BaseModel


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    # App info
    APP_NAME: str = "Pneumonia Diagnosis API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "API chẩn đoán viêm phổi từ ảnh X-quang ngực "
        "sử dụng EfficientNet-B4 và Grad-CAM"
    )
    DEBUG: bool = True

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS - cho phép Frontend kết nối
    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",   # React dev server
        "http://localhost:5173",   # Vite dev server
        "http://localhost:8080",   # Vue dev server
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ]

    # Model AI
    MODEL_PATH: str = os.getenv(
        "MODEL_PATH", "models/best_efficientnet_b4.pth"
    )
    IMAGE_SIZE: int = 384
    CLASS_NAMES: list[str] = ["NORMAL", "PNEUMONIA"]

    # Upload
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: list[str] = [".jpg", ".jpeg", ".png", ".bmp", ".dcm"]


settings = Settings()
