"""Configuration settings and reliable model storage/download helpers for OCR Hub."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Literal

import onnxruntime as ort
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelTier = Literal["fast", "accurate"]
AuthMode = Literal["builtin", "key", "none"]

_USER_AGENT = "ocr-hub/0.5.0"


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
    max_image_side: int = 3840
    max_pdf_pages: int = 20
    intra_threads: int = 0
    model_dir: str = ""
    auto_orient: bool = True
    enable_slice: bool = True
    pdf_native_text: bool = True
    pdf_dpi: int = 300
    builtin_model_dir: str = ""


def get_settings() -> Settings:
    """Return current application settings."""
    return Settings()


def resolve_effective_model_dir(model_dir: str = "") -> Path:
    """Resolve active writable model directory (default ~/.cache/ocr-hub/models)."""
    clean = model_dir.strip()
    if clean:
        return Path(clean).expanduser().resolve()
    return (Path.home() / ".cache" / "ocr-hub" / "models").resolve()


def resolve_builtin_model_dir(builtin_model_dir: str = "") -> Path | None:
    """Resolve optional built-in fallback model directory if configured."""
    clean = builtin_model_dir.strip()
    if not clean:
        return None
    return Path(clean).expanduser().resolve()


def verify_sha256(file_path: Path, expected_sha256: str | None) -> bool:
    """Verify file existence, non-zero size, and optional SHA256 digest."""
    if not file_path.is_file() or file_path.stat().st_size <= 0:
        return False
    if not expected_sha256:
        return True
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected_sha256.strip().lower()


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes atomically via a temporary file in the target directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_copy_file(src_path: Path, dst_path: Path) -> None:
    """Copy a file atomically via a temporary file and os.replace."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def sync_builtin_models(effective_dir: Path, builtin_model_dir: str = "") -> None:
    """Copy pre-baked .onnx/.txt model files from builtin_model_dir if missing in effective_dir."""
    builtin_dir = resolve_builtin_model_dir(builtin_model_dir)
    if builtin_dir is None or not builtin_dir.is_dir() or builtin_dir == effective_dir:
        return

    try:
        effective_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return

    for src in builtin_dir.iterdir():
        if not src.is_file() or src.suffix.lower() not in (".onnx", ".txt"):
            continue
        dst = effective_dir / src.name
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        try:
            _atomic_copy_file(src, dst)
        except OSError:
            continue


def _fetch_bytes_with_retries(url: str, *, retries: int = 3, timeout: float = 90.0) -> bytes:
    """Download bytes from url with User-Agent and exponential backoff retries."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (
            urllib.error.URLError,
            OSError,
            TimeoutError,
            RuntimeError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
            zipfile.BadZipFile,
        ) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(float(2**attempt))
    raise RuntimeError(f"Failed to download {url}: {last_exc}") from last_exc


def _check_existing_or_builtin(
    filename: str,
    expected_sha256: str | None,
    *,
    model_dir: str,
    builtin_model_dir: str,
) -> tuple[Path | None, Path]:
    """Return (ready_path_or_none, target_path) checking cache and builtin_model_dir."""
    effective_dir = resolve_effective_model_dir(model_dir)
    target_path = effective_dir / filename
    if verify_sha256(target_path, expected_sha256):
        return target_path, target_path

    if target_path.exists():
        target_path.unlink(missing_ok=True)

    builtin_dir = resolve_builtin_model_dir(builtin_model_dir)
    if builtin_dir is not None and builtin_dir != effective_dir:
        builtin_path = builtin_dir / filename
        if verify_sha256(builtin_path, expected_sha256):
            try:
                _atomic_copy_file(builtin_path, target_path)
                if verify_sha256(target_path, expected_sha256):
                    return target_path, target_path
            except OSError:
                return builtin_path, target_path

    return None, target_path


def ensure_model_from_url(
    filename: str,
    url: str,
    expected_sha256: str | None = None,
    *,
    model_dir: str = "",
    builtin_model_dir: str = "",
) -> Path:
    """Return verified local ONNX path, copying from builtin_model_dir or downloading atomically."""
    ready, target_path = _check_existing_or_builtin(
        filename,
        expected_sha256,
        model_dir=model_dir,
        builtin_model_dir=builtin_model_dir,
    )
    if ready is not None:
        return ready

    data = _fetch_bytes_with_retries(url)
    if expected_sha256:
        actual = hashlib.sha256(data).hexdigest().lower()
        if actual != expected_sha256.strip().lower():
            raise RuntimeError(
                f"SHA256 mismatch for {filename}: expected {expected_sha256}, got {actual}"
            )
    _atomic_write_bytes(target_path, data)
    return target_path


def ensure_wheel_model(
    filename: str,
    member_path: str,
    json_urls: Sequence[str],
    *,
    version: str = "0.0.11",
    expected_sha256: str | None = None,
    model_dir: str = "",
    builtin_model_dir: str = "",
) -> Path:
    """Extract an ONNX file from a PyPI wheel in memory with fallback mirrors and SHA256 check."""
    ready, target_path = _check_existing_or_builtin(
        filename,
        expected_sha256,
        model_dir=model_dir,
        builtin_model_dir=builtin_model_dir,
    )
    if ready is not None:
        return ready

    last_exc: Exception | None = None
    for json_url in json_urls:
        try:
            meta = json.loads(_fetch_bytes_with_retries(json_url, timeout=30.0).decode("utf-8"))
            candidates = meta.get("urls") or meta.get("releases", {}).get(version, [])
            wheel_url = ""
            for item in candidates:
                item_url = str(item.get("url", ""))
                if item.get("packagetype") == "bdist_wheel" or item_url.endswith(".whl"):
                    wheel_url = item_url
                    break
            if not wheel_url:
                raise RuntimeError(f"No wheel URL found in {json_url}")

            wheel_bytes = _fetch_bytes_with_retries(wheel_url, timeout=90.0)
            with zipfile.ZipFile(BytesIO(wheel_bytes)) as zf:
                data = zf.read(member_path)

            if not data:
                raise RuntimeError(f"Extracted empty payload for {member_path}")
            if expected_sha256:
                actual = hashlib.sha256(data).hexdigest().lower()
                if actual != expected_sha256.strip().lower():
                    raise RuntimeError(
                        f"SHA256 mismatch for {filename}: expected {expected_sha256}, got {actual}"
                    )
            _atomic_write_bytes(target_path, data)
            return target_path
        except (
            urllib.error.URLError,
            OSError,
            TimeoutError,
            RuntimeError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
            zipfile.BadZipFile,
        ) as exc:
            last_exc = exc

    raise RuntimeError(f"Failed to acquire {filename} from PyPI mirrors: {last_exc}") from last_exc


def make_ort_session(model_path: Path, intra_threads: int = 0) -> ort.InferenceSession:
    """Create a CPU ONNX Runtime InferenceSession with capped intra-op threads."""
    sess_opt = ort.SessionOptions()
    sess_opt.log_severity_level = 4
    sess_opt.enable_cpu_mem_arena = False
    sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    cpu_count = os.cpu_count() or 1
    if intra_threads > 0:
        sess_opt.intra_op_num_threads = max(1, min(int(intra_threads), cpu_count))
    else:
        sess_opt.intra_op_num_threads = max(1, min(2, cpu_count))
    sess_opt.inter_op_num_threads = 1

    return ort.InferenceSession(
        str(model_path),
        sess_options=sess_opt,
        providers=["CPUExecutionProvider"],
    )
