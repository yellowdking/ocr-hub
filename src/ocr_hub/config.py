"""Configuration settings for OCR Hub."""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ModelTier = Literal["fast", "accurate"]
AuthMode = Literal["builtin", "key", "none"]


class Settings(BaseSettings):
    """Runtime settings loaded from OCR_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="OCR_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 18620
    auth_mode: AuthMode = "builtin"
    api_key: str = ""
    allow_anonymous: bool = False
    require_signature: bool = False
    signature_ttl_seconds: int = 300
    ticket_ttl_seconds: int = 600
    allowed_ips: str = ""
    cors_origins: str = "*"
    web_ui: bool = False
    enable_docs: bool = False
    auth_max_failures: int = 10
    auth_ban_seconds: int = 600
    rate_limit_rpm: int = 30
    rate_limit_burst: int = 10
    handshake_rpm: int = 20
    max_per_ip_inflight: int = 2
    ssl_certfile: str = ""
    ssl_keyfile: str = ""
    default_model: ModelTier = "fast"
    preload_default: bool = False
    idle_unload_seconds: int = 300
    max_concurrency: int = 2
    max_queue: int = 16
    max_upload_mb: int = 15
    max_image_side: int = 4096
    max_pdf_pages: int = 20
    intra_threads: int = 0
    model_dir: str = ""


def get_settings() -> Settings:
    """Return current application settings."""
    return Settings()
