# Pneumonia Diagnosis Backend API

Hệ thống API phục vụ chẩn đoán bệnh viêm phổi từ ảnh X-quang, sử dụng **FastAPI**.
Hiện tại hệ thống đang ở **Phase 1**: cung cấp các Mock API để Frontend có thể tích hợp và test trước.

## Cấu trúc thư mục

```
backend/
├── app/
│   ├── main.py        # Điểm khởi đầu của ứng dụng FastAPI
│   ├── routes.py      # Định nghĩa các endpoint (Mock API)
│   ├── schemas.py     # Pydantic models cho request/response
│   ├── config.py      # Cấu hình biến môi trường
│   └── mock_data.py   # Dữ liệu tĩnh dùng để giả lập response
├── tests/             # Pytest suite
├── requirements.txt   # Các thư viện phụ thuộc
└── pytest.ini         # Cấu hình pytest
```

## Cài đặt và Chạy (Local)

1. **Cài đặt môi trường:**
   ```bash
   cd backend
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Mac/Linux:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Chạy Server:**
   ```bash
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```

3. **Xem tài liệu API:**
   - Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
   - ReDoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

## Chạy Test

Để đảm bảo mọi API đang hoạt động đúng cấu trúc:

```bash
cd backend
pytest tests/ -v
```

## CI/CD Workflow

Hệ thống đã được thiết lập sẵn workflow GitHub Actions trong thư mục `.github/workflows/backend-ci.yml`.
Khi bạn push code hoặc tạo Pull Request vào nhánh `main` hay `develop` có thay đổi trong thư mục `backend/`, Github Actions sẽ tự động:
1. Cài đặt Python và các thư viện.
2. Chạy toàn bộ test bằng `pytest`.
3. Kiểm tra xem API có thể khởi động thành công hay không.
4. Kiểm tra format code bằng `ruff`.
