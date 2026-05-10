"""
Router cho các API chẩn đoán bệnh viêm phổi.
Hiện tại trả về dữ liệu mock, sẽ tích hợp model thật ở Sprint sau.
"""
import random
from datetime import datetime

from fastapi import APIRouter, File, UploadFile, HTTPException, Query

from app.config import settings
from app.mock_data import (
    MOCK_DIAGNOSIS_PNEUMONIA,
    MOCK_DIAGNOSIS_NORMAL,
    MOCK_HISTORY,
    MOCK_STATISTICS,
)

router = APIRouter(prefix="/api/v1", tags=["Diagnosis"])


# ─── POST /api/v1/predict ───────────────────────────────────────
@router.post(
    "/predict",
    summary="Chẩn đoán viêm phổi từ ảnh X-quang",
    description=(
        "Upload ảnh X-quang ngực, API sẽ trả về kết quả chẩn đoán "
        "(NORMAL/PNEUMONIA), độ tin cậy và ảnh heatmap Grad-CAM."
    ),
    response_description="Kết quả chẩn đoán kèm heatmap",
)
async def predict_xray(
    file: UploadFile = File(
        ..., description="File ảnh X-quang (.jpg, .png, .bmp, .dcm)"
    ),
):
    """
    🔬 **Mock API** - Chẩn đoán viêm phổi

    Hiện tại trả về kết quả giả ngẫu nhiên (PNEUMONIA hoặc NORMAL).
    Sẽ được thay thế bằng model EfficientNet-B4 + Grad-CAM thật.
    """
    # Validate file extension
    if file.filename:
        ext = "." + file.filename.rsplit(".", 1)[-1].lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail={
                    "success": False,
                    "error_code": "INVALID_FILE_TYPE",
                    "message": (
                        f"Định dạng file không hỗ trợ: {ext}. "
                        f"Chỉ chấp nhận: {', '.join(settings.ALLOWED_EXTENSIONS)}"
                    ),
                },
            )

    # Validate file size
    contents = await file.read()
    file_size_mb = len(contents) / (1024 * 1024)
    if file_size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail={
                "success": False,
                "error_code": "FILE_TOO_LARGE",
                "message": (
                    f"File quá lớn ({file_size_mb:.1f}MB). "
                    f"Giới hạn: {settings.MAX_FILE_SIZE_MB}MB"
                ),
            },
        )

    # 🎭 Mock: Random trả về PNEUMONIA hoặc NORMAL
    mock_result = random.choice(
        [MOCK_DIAGNOSIS_PNEUMONIA, MOCK_DIAGNOSIS_NORMAL]
    )
    mock_result["timestamp"] = datetime.now().isoformat()
    return mock_result


# ─── GET /api/v1/history ────────────────────────────────────────
@router.get(
    "/history",
    summary="Lấy lịch sử chẩn đoán",
    description="Trả về danh sách các lần chẩn đoán trước đó, hỗ trợ phân trang.",
)
async def get_diagnosis_history(
    page: int = Query(1, ge=1, description="Số trang"),
    per_page: int = Query(10, ge=1, le=50, description="Số bản ghi mỗi trang"),
    diagnosis_filter: str | None = Query(
        None,
        alias="diagnosis",
        description="Lọc theo kết quả: NORMAL hoặc PNEUMONIA",
    ),
):
    """
    📋 **Mock API** - Lịch sử chẩn đoán

    Trả về danh sách cố định 5 bản ghi giả.
    """
    filtered = MOCK_HISTORY
    if diagnosis_filter:
        filtered = [
            h for h in MOCK_HISTORY
            if h["diagnosis"] == diagnosis_filter.upper()
        ]

    start = (page - 1) * per_page
    end = start + per_page
    paginated = filtered[start:end]

    return {
        "success": True,
        "total": len(filtered),
        "page": page,
        "per_page": per_page,
        "data": paginated,
    }


# ─── GET /api/v1/history/{diagnosis_id} ─────────────────────────
@router.get(
    "/history/{diagnosis_id}",
    summary="Xem chi tiết một lần chẩn đoán",
    description="Trả về thông tin chi tiết của một lần chẩn đoán cụ thể.",
)
async def get_diagnosis_detail(diagnosis_id: str):
    """
    🔍 **Mock API** - Chi tiết chẩn đoán

    Tìm bản ghi theo ID trong dữ liệu mock.
    """
    for record in MOCK_HISTORY:
        if record["id"] == diagnosis_id:
            return {"success": True, "data": record}

    raise HTTPException(
        status_code=404,
        detail={
            "success": False,
            "error_code": "NOT_FOUND",
            "message": f"Không tìm thấy bản ghi chẩn đoán: {diagnosis_id}",
        },
    )


# ─── GET /api/v1/statistics ─────────────────────────────────────
@router.get(
    "/statistics",
    summary="Thống kê tổng quan",
    description="Trả về dữ liệu thống kê: tổng số chẩn đoán, tỷ lệ viêm phổi, xu hướng 7 ngày.",
)
async def get_statistics():
    """
    📊 **Mock API** - Thống kê

    Trả về dữ liệu thống kê cố định.
    """
    MOCK_STATISTICS["timestamp"] = datetime.now().isoformat()
    return MOCK_STATISTICS
