"""
Test suite cho Mock APIs.
Chạy: pytest tests/ -v
"""
import pytest
from httpx import AsyncClient, ASGITransport

from app.main import app


@pytest.fixture
async def client():
    """Tạo async test client."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ─── Test Root ───────────────────────────────────────────────────
@pytest.mark.anyio
async def test_root(client):
    """Test endpoint gốc trả về thông tin API."""
    response = await client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "🟢 Running"
    assert "version" in data


# ─── Test Health ─────────────────────────────────────────────────
@pytest.mark.anyio
async def test_health(client):
    """Test health check endpoint."""
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data


# ─── Test Predict ────────────────────────────────────────────────
@pytest.mark.anyio
async def test_predict_valid_image(client):
    """Test chẩn đoán với file ảnh hợp lệ."""
    # Tạo file ảnh giả (1x1 pixel PNG)
    fake_image = (
        b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01'
        b'\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00'
        b'\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00'
        b'\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82'
    )
    response = await client.post(
        "/api/v1/predict",
        files={"file": ("test_xray.png", fake_image, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["diagnosis"] in ["PNEUMONIA", "NORMAL"]
    assert 0 <= data["data"]["confidence"] <= 100
    assert "heatmap_base64" in data["data"]


@pytest.mark.anyio
async def test_predict_invalid_file_type(client):
    """Test từ chối file không phải ảnh."""
    response = await client.post(
        "/api/v1/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


# ─── Test History ────────────────────────────────────────────────
@pytest.mark.anyio
async def test_get_history(client):
    """Test lấy danh sách lịch sử."""
    response = await client.get("/api/v1/history")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert isinstance(data["data"], list)
    assert data["total"] > 0


@pytest.mark.anyio
async def test_get_history_with_filter(client):
    """Test lọc lịch sử theo kết quả chẩn đoán."""
    response = await client.get("/api/v1/history?diagnosis=PNEUMONIA")
    assert response.status_code == 200
    data = response.json()
    for record in data["data"]:
        assert record["diagnosis"] == "PNEUMONIA"


@pytest.mark.anyio
async def test_get_history_detail(client):
    """Test xem chi tiết một bản ghi."""
    response = await client.get("/api/v1/history/diag_001")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["id"] == "diag_001"


@pytest.mark.anyio
async def test_get_history_detail_not_found(client):
    """Test trả về 404 khi không tìm thấy bản ghi."""
    response = await client.get("/api/v1/history/not_exist")
    assert response.status_code == 404


# ─── Test Statistics ─────────────────────────────────────────────
@pytest.mark.anyio
async def test_get_statistics(client):
    """Test lấy thống kê."""
    response = await client.get("/api/v1/statistics")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    stats = data["data"]
    assert stats["total_diagnoses"] > 0
    assert stats["pneumonia_count"] + stats["normal_count"] == stats["total_diagnoses"]
    assert isinstance(stats["weekly_trend"], list)
    assert len(stats["weekly_trend"]) == 7
