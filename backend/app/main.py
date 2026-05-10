"""
Main FastAPI Application - Hệ thống Chẩn đoán Viêm phổi từ X-quang
====================================================================

Khởi chạy:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Swagger UI:
    http://localhost:8000/docs

ReDoc:
    http://localhost:8000/redoc
"""
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes import router as diagnosis_router


def create_app() -> FastAPI:
    """Factory function tạo FastAPI application."""

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.APP_DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ─── CORS Middleware ─────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── Include Routers ─────────────────────────────────────────
    app.include_router(diagnosis_router)

    # ─── Root Endpoint ───────────────────────────────────────────
    @app.get(
        "/",
        tags=["Root"],
        summary="Trang chủ API",
    )
    async def root():
        """Endpoint gốc - thông tin tổng quan về API."""
        return {
            "app": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "description": settings.APP_DESCRIPTION,
            "docs": "/docs",
            "redoc": "/redoc",
            "status": "🟢 Running",
        }

    # ─── Health Check ────────────────────────────────────────────
    @app.get(
        "/health",
        tags=["Health"],
        summary="Kiểm tra sức khỏe hệ thống",
    )
    async def health_check():
        """
        🏥 Health Check Endpoint

        Kiểm tra trạng thái hoạt động của API server.
        CI/CD pipeline sẽ gọi endpoint này để verify deployment.
        """
        return {
            "status": "healthy",
            "version": settings.APP_VERSION,
            "model_loaded": False,  # Sẽ chuyển thành True khi tích hợp model
            "timestamp": datetime.now().isoformat(),
        }

    return app


# Tạo app instance
app = create_app()
