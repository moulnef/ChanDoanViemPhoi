"""
Dữ liệu giả (Mock Data) cho các API.
Frontend có thể test tích hợp ngay mà không cần model AI thật.

⚠️ File này sẽ được thay thế bằng logic AI thật ở Sprint sau.
"""
import base64
from datetime import datetime, timedelta

# ─── Heatmap giả (ảnh PNG 1x1 pixel đỏ, mã hoá base64) ─────────
# Trong production sẽ là ảnh Grad-CAM thật từ model
MOCK_HEATMAP_BASE64 = base64.b64encode(
    # PNG 1x1 pixel đỏ (minimal valid PNG)
    b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01'
    b'\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00'
    b'\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00'
    b'\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82'
).decode('utf-8')


# ─── Kết quả chẩn đoán giả ──────────────────────────────────────
MOCK_DIAGNOSIS_PNEUMONIA = {
    "success": True,
    "message": "Chẩn đoán thành công",
    "data": {
        "diagnosis": "PNEUMONIA",
        "confidence": 94.57,
        "heatmap_base64": MOCK_HEATMAP_BASE64,
    },
    "processing_time_ms": 245.3,
    "timestamp": datetime.now().isoformat(),
}

MOCK_DIAGNOSIS_NORMAL = {
    "success": True,
    "message": "Chẩn đoán thành công",
    "data": {
        "diagnosis": "NORMAL",
        "confidence": 88.12,
        "heatmap_base64": MOCK_HEATMAP_BASE64,
    },
    "processing_time_ms": 198.7,
    "timestamp": datetime.now().isoformat(),
}


# ─── Lịch sử chẩn đoán giả ─────────────────────────────────────
def _generate_mock_history() -> list[dict]:
    """Tạo danh sách lịch sử chẩn đoán giả."""
    now = datetime.now()
    records = [
        {
            "id": "diag_001",
            "patient_id": "BN_2024_001",
            "diagnosis": "PNEUMONIA",
            "confidence": 94.57,
            "image_filename": "xray_001.png",
            "created_at": (now - timedelta(hours=1)).isoformat(),
            "doctor_note": "Viêm phổi thuỳ dưới phải, cần nhập viện",
        },
        {
            "id": "diag_002",
            "patient_id": "BN_2024_002",
            "diagnosis": "NORMAL",
            "confidence": 91.23,
            "image_filename": "xray_002.png",
            "created_at": (now - timedelta(hours=3)).isoformat(),
            "doctor_note": None,
        },
        {
            "id": "diag_003",
            "patient_id": "BN_2024_003",
            "diagnosis": "PNEUMONIA",
            "confidence": 87.65,
            "image_filename": "xray_003.png",
            "created_at": (now - timedelta(hours=5)).isoformat(),
            "doctor_note": "Theo dõi thêm, chụp lại sau 3 ngày",
        },
        {
            "id": "diag_004",
            "patient_id": "BN_2024_004",
            "diagnosis": "NORMAL",
            "confidence": 96.44,
            "image_filename": "xray_004.png",
            "created_at": (now - timedelta(days=1)).isoformat(),
            "doctor_note": None,
        },
        {
            "id": "diag_005",
            "patient_id": "BN_2024_005",
            "diagnosis": "PNEUMONIA",
            "confidence": 78.90,
            "image_filename": "xray_005.png",
            "created_at": (now - timedelta(days=1, hours=2)).isoformat(),
            "doctor_note": "Nghi ngờ viêm phổi, cần xét nghiệm thêm",
        },
    ]
    return records


MOCK_HISTORY = _generate_mock_history()


# ─── Thống kê giả ───────────────────────────────────────────────
def _generate_weekly_trend() -> list[dict]:
    """Tạo dữ liệu xu hướng 7 ngày gần nhất."""
    now = datetime.now()
    trend = []
    for i in range(6, -1, -1):
        day = now - timedelta(days=i)
        # Dữ liệu giả - số lượng random nhưng hợp lý
        pneumonia = [3, 5, 2, 4, 6, 3, 4][6 - i]
        normal = [7, 4, 8, 6, 5, 7, 5][6 - i]
        trend.append({
            "date": day.strftime("%Y-%m-%d"),
            "pneumonia": pneumonia,
            "normal": normal,
            "total": pneumonia + normal,
        })
    return trend


MOCK_STATISTICS = {
    "success": True,
    "data": {
        "total_diagnoses": 1247,
        "pneumonia_count": 523,
        "normal_count": 724,
        "pneumonia_rate": 41.94,
        "avg_confidence": 91.23,
        "today_count": 15,
        "weekly_trend": _generate_weekly_trend(),
    },
    "timestamp": datetime.now().isoformat(),
}
