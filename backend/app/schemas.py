"""
Pydantic schemas cho request/response của API.
Định nghĩa cấu trúc dữ liệu chuẩn để Frontend dễ dàng tích hợp.
"""
from datetime import datetime
from pydantic import BaseModel, Field


# ─── Health Check ────────────────────────────────────────────────
class HealthResponse(BaseModel):
    """Response cho endpoint kiểm tra sức khỏe hệ thống."""
    status: str = Field(..., example="healthy")
    version: str = Field(..., example="1.0.0")
    model_loaded: bool = Field(..., example=True)
    timestamp: datetime


# ─── Diagnosis (Chẩn đoán) ──────────────────────────────────────
class DiagnosisResult(BaseModel):
    """Kết quả chẩn đoán chính."""
    diagnosis: str = Field(
        ...,
        description="Kết quả chẩn đoán: NORMAL hoặc PNEUMONIA",
        example="PNEUMONIA"
    )
    confidence: float = Field(
        ...,
        description="Độ tin cậy (0-100%)",
        ge=0, le=100,
        example=94.57
    )
    heatmap_base64: str = Field(
        ...,
        description="Ảnh Grad-CAM heatmap dạng Base64 PNG"
    )


class DiagnosisResponse(BaseModel):
    """Response đầy đủ từ API chẩn đoán."""
    success: bool = True
    message: str = "Chẩn đoán thành công"
    data: DiagnosisResult
    processing_time_ms: float = Field(
        ...,
        description="Thời gian xử lý (ms)",
        example=245.3
    )
    timestamp: datetime


# ─── History (Lịch sử) ──────────────────────────────────────────
class HistoryItem(BaseModel):
    """Một bản ghi lịch sử chẩn đoán."""
    id: str = Field(..., example="diag_001")
    patient_id: str = Field(..., example="BN_2024_001")
    diagnosis: str = Field(..., example="PNEUMONIA")
    confidence: float = Field(..., example=94.57)
    image_filename: str = Field(..., example="xray_001.png")
    created_at: datetime
    doctor_note: str | None = Field(None, example="Cần theo dõi thêm")


class HistoryListResponse(BaseModel):
    """Response danh sách lịch sử."""
    success: bool = True
    total: int
    page: int = 1
    per_page: int = 10
    data: list[HistoryItem]


# ─── Statistics (Thống kê) ───────────────────────────────────────
class StatisticsData(BaseModel):
    """Dữ liệu thống kê tổng quan."""
    total_diagnoses: int = Field(..., example=1247)
    pneumonia_count: int = Field(..., example=523)
    normal_count: int = Field(..., example=724)
    pneumonia_rate: float = Field(
        ...,
        description="Tỷ lệ viêm phổi (%)",
        example=41.94
    )
    avg_confidence: float = Field(..., example=91.23)
    today_count: int = Field(..., example=15)
    weekly_trend: list[dict] = Field(
        ...,
        description="Xu hướng 7 ngày gần nhất"
    )


class StatisticsResponse(BaseModel):
    """Response thống kê."""
    success: bool = True
    data: StatisticsData
    timestamp: datetime


# ─── Error ───────────────────────────────────────────────────────
class ErrorResponse(BaseModel):
    """Response khi có lỗi."""
    success: bool = False
    error_code: str = Field(..., example="INVALID_IMAGE")
    message: str = Field(..., example="File không phải ảnh X-quang hợp lệ")
    detail: str | None = None
