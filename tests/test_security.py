"""Security tests: built-in zero-key `OHP-v1` protocol, rate/concurrency quotas, proxy bridge, and optional key mode."""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import threading
import time
import urllib.request
from pathlib import Path

import httpx
import pytest
from conftest import StubOcrManager, make_text_image_bytes
from fastapi.testclient import TestClient

from ocr_hub import OcrClient, __version__
from ocr_hub.app import create_app
from ocr_hub.cli import create_loopback_proxy_server
from ocr_hub.cli import main as cli_main
from ocr_hub.client import compute_handshake_proof, derive_session_key
from ocr_hub.config import Settings
from ocr_hub.security import AuthRateLimiter, IpQuotaLimiter, ReplayCache, compute_hmac_signature


def _sign_headers(
    secret: str,
    method: str,
    path_with_query: str,
    body: bytes,
    *,
    ticket: str = "",
    timestamp: str | None = None,
    nonce: str | None = None,
) -> dict[str, str]:
    ts = timestamp if timestamp is not None else str(int(time.time()))
    nc = nonce if nonce is not None else secrets.token_hex(16)
    sig = compute_hmac_signature(secret, ts, nc, method, path_with_query, body)
    hdrs = {
        "X-OCR-Timestamp": ts,
        "X-OCR-Nonce": nc,
        "X-OCR-Signature": sig,
    }
    if ticket:
        hdrs["X-OCR-Ticket"] = ticket
    return hdrs


def _ohp_handshake_in_testclient(
    client: TestClient,
    *,
    ts_override: int | None = None,
    client_name: str = "ocr-hub-sdk/1",
) -> tuple[str, str]:
    c_nonce = secrets.token_hex(16)
    ts = int(time.time()) if ts_override is None else ts_override
    proof = compute_handshake_proof(ts, c_nonce, client_name)
    r = client.post(
        "/v1/handshake",
        json={"client_nonce": c_nonce, "ts": ts, "client": client_name},
        headers={"X-OCR-Proof": proof},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    return body["ticket"], derive_session_key(c_nonce, body["server_nonce"])


def test_default_builtin_zero_key_mode_and_explicit_key_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OCR_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("OCR_API_KEY", raising=False)
    monkeypatch.delenv("OCR_AUTH_MODE", raising=False)
    monkeypatch.delenv("OCR_ALLOW_ANONYMOUS", raising=False)

    # 1. Default mode is `builtin`: creates ZERO `.api_key` file on disk
    cfg_default = Settings(model_dir=str(tmp_path))
    assert cfg_default.auth_mode == "builtin"
    app_builtin = create_app(settings=cfg_default, manager=StubOcrManager(cfg_default))
    key_file = tmp_path / ".api_key"
    assert not key_file.exists()
    assert app_builtin.state.auth_mode == "builtin"
    assert app_builtin.state.api_key == ""

    assert cli_main(["key"]) == 0
    assert capsys.readouterr().out.strip() == "内置协议防护"

    img = make_text_image_bytes(["BuiltinDefault"])
    with TestClient(app_builtin, client=("198.51.100.10", 50000)) as client:
        # Bare curl / scanner is rejected with 401
        r_bare = client.post("/v1/ocr", content=img, headers={"Content-Type": "image/png"})
        assert r_bare.status_code == 401
        assert "协议握手" in r_bare.json()["detail"]

        # Forged handshake proof is rejected with 401
        r_bad_hs = client.post(
            "/v1/handshake",
            json={"client_nonce": secrets.token_hex(16), "ts": int(time.time()), "client": "bot"},
            headers={"X-OCR-Proof": "0" * 64},
        )
        assert r_bad_hs.status_code == 401

        # Valid OHP-v1 handshake + signed OCR succeeds without any manual API key
        ticket, session_key = _ohp_handshake_in_testclient(client)
        hdrs = {"Content-Type": "image/png"}
        hdrs.update(_sign_headers(session_key, "POST", "/v1/ocr", img, ticket=ticket))
        r_ok = client.post("/v1/ocr", content=img, headers=hdrs)
        assert r_ok.status_code == 200
        assert "Stub" in r_ok.json()["text"]

        # Ticket bound to 198.51.100.10 cannot be replayed from 198.51.100.99
        with TestClient(app_builtin, client=("198.51.100.99", 50000)) as thief:
            thief_hdrs = {"Content-Type": "image/png"}
            thief_hdrs.update(_sign_headers(session_key, "POST", "/v1/ocr", img, ticket=ticket))
            r_stolen = thief.post("/v1/ocr", content=img, headers=thief_hdrs)
            assert r_stolen.status_code == 401
            assert r_stolen.json()["detail"] == "票据无效"

        # Clock skew > 5 min on handshake returns 409 with `server_time` for automatic client recovery
        skew_nonce = secrets.token_hex(16)
        skew_ts = int(time.time()) - 900
        skew_proof = compute_handshake_proof(skew_ts, skew_nonce, "ocr-hub-sdk/1")
        r_skew = client.post(
            "/v1/handshake",
            json={"client_nonce": skew_nonce, "ts": skew_ts, "client": "ocr-hub-sdk/1"},
            headers={"X-OCR-Proof": skew_proof},
        )
        assert r_skew.status_code == 409
        assert "server_time" in r_skew.json()

    # 2. Explicit `auth_mode="key"` still persists `.api_key` cleanly
    cfg_key = Settings(auth_mode="key", model_dir=str(tmp_path))
    app_key = create_app(settings=cfg_key, manager=StubOcrManager(cfg_key))
    assert key_file.is_file()
    generated_key = key_file.read_text(encoding="utf-8").strip()
    assert generated_key.startswith("ocr_")
    assert app_key.state.api_key == generated_key


def test_default_route_lockdown_and_loopback_health(tmp_path: Path) -> None:
    cfg = Settings(model_dir=str(tmp_path))
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))
    img = make_text_image_bytes(["Lockdown"])

    with TestClient(app, client=("203.0.113.25", 50000)) as ext_client:
        assert ext_client.get("/").status_code == 404
        assert ext_client.get("/docs").status_code == 404
        assert ext_client.get("/redoc").status_code == 404
        assert ext_client.get("/openapi.json").status_code == 404

        # Unauthenticated liveness probes (/health, /healthz) stay green externally
        assert ext_client.get("/health").status_code == 200
        assert ext_client.get("/health").json() == {"status": "ok"}
        assert ext_client.get("/healthz").status_code == 200

        # External /v1/health requires OHP-v1 auth
        assert ext_client.get("/v1/health").status_code == 401
        ticket, skey = _ohp_handshake_in_testclient(ext_client)
        r_ext_health = ext_client.get(
            "/v1/health",
            headers=_sign_headers(skey, "GET", "/v1/health", b"", ticket=ticket),
        )
        assert r_ext_health.status_code == 200
        assert r_ext_health.json()["version"] == __version__

    # Loopback caller (container HEALTHCHECK): /v1/health -> 200 without auth, /v1/ocr still 401
    for loopback_ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        with TestClient(app, client=(loopback_ip, 50000)) as lo_client:
            assert lo_client.get("/v1/health").status_code == 200
            assert lo_client.get("/v1/models").status_code == 401
            assert lo_client.post("/v1/ocr", content=img).status_code == 401


def test_ip_quota_limiter_and_per_ip_concurrency_cap() -> None:
    cfg = Settings(rate_limit_rpm=12, rate_limit_burst=3, max_per_ip_inflight=1)
    stub = StubOcrManager(cfg)
    app = create_app(settings=cfg, manager=stub)
    img = make_text_image_bytes(["Quota"])

    with TestClient(app, client=("198.51.100.60", 50000)) as caller:
        ticket, skey = _ohp_handshake_in_testclient(caller)
        for _ in range(3):
            hdrs = {"Content-Type": "image/png"}
            hdrs.update(_sign_headers(skey, "POST", "/v1/ocr", img, ticket=ticket))
            assert caller.post("/v1/ocr", content=img, headers=hdrs).status_code == 200

        # 4th immediate burst request hits 429 IpQuotaLimiter
        hdrs4 = {"Content-Type": "image/png"}
        hdrs4.update(_sign_headers(skey, "POST", "/v1/ocr", img, ticket=ticket))
        r429 = caller.post("/v1/ocr", content=img, headers=hdrs4)
        assert r429.status_code == 429
        assert r429.json()["detail"] == "请求过于频繁"

    # Per-IP concurrency cap test
    class _SlowStub(StubOcrManager):
        async def recognize_bytes(self, *args: object, **kwargs: object):  # type: ignore[override]
            await asyncio.sleep(0.18)
            return await super().recognize_bytes(*args, **kwargs)  # type: ignore[arg-type]

    slow_cfg = Settings(rate_limit_rpm=120, rate_limit_burst=20, max_per_ip_inflight=1)
    slow_app = create_app(settings=slow_cfg, manager=_SlowStub(slow_cfg))

    async def _run_concurrent_check() -> list[int]:
        transport = httpx.ASGITransport(app=slow_app, client=("198.51.100.71", 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            c_nonce = secrets.token_hex(16)
            ts = int(time.time())
            proof = compute_handshake_proof(ts, c_nonce)
            hs = await ac.post(
                "/v1/handshake",
                json={"client_nonce": c_nonce, "ts": ts, "client": "ocr-hub-sdk/1"},
                headers={"X-OCR-Proof": proof},
            )
            ticket = hs.json()["ticket"]
            skey = derive_session_key(c_nonce, hs.json()["server_nonce"])

            async def _one() -> int:
                h = {"Content-Type": "image/png"}
                h.update(_sign_headers(skey, "POST", "/v1/ocr", img, ticket=ticket))
                resp = await ac.post("/v1/ocr", content=img, headers=h)
                return resp.status_code

            return list(await asyncio.gather(_one(), _one()))

    codes = asyncio.run(_run_concurrent_check())
    assert sorted(codes) == [200, 429]


def test_real_sdk_client_and_loopback_proxy_bridge() -> None:
    import uvicorn

    cfg = Settings()
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))

    # Bind ephemeral port for real TCP test of OcrClient + loopback proxy
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        api_port = s.getsockname()[1]

    uvi_cfg = uvicorn.Config(app, host="127.0.0.1", port=api_port, log_level="error")
    server = uvicorn.Server(uvi_cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.05)

        img = make_text_image_bytes(["LiveSDK"])

        # 1. Zero-key OcrClient(host, port)
        sdk = OcrClient("127.0.0.1", api_port)
        ping = sdk.ping()
        assert ping["ok"] is True
        txt = sdk.recognize_bytes(img, mime="image/png", fmt="text")
        assert txt == "示例文本 Stub 123"

        # 2. Loopback proxy bridge (`ocr-hub proxy`) for 3rd-party tools
        proxy_srv = create_loopback_proxy_server(f"127.0.0.1:{api_port}", "127.0.0.1:0")
        proxy_port = proxy_srv.server_address[1]
        pt = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
        pt.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/ocr?format=text",
                data=img,
                headers={"Content-Type": "image/png"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                assert resp.status == 200
                assert resp.read().decode("utf-8") == "示例文本 Stub 123"
        finally:
            proxy_srv.shutdown()
            proxy_srv.server_close()
    finally:
        server.should_exit = True
        t.join(timeout=5)


def test_explicit_hmac_key_mode_backward_compatibility() -> None:
    secret = "hmac-super-secret-2026"
    cfg = Settings(
        api_key=secret,
        require_signature=True,
        signature_ttl_seconds=300,
        max_upload_mb=1,
    )
    stub = StubOcrManager(cfg)
    app = create_app(settings=cfg, manager=stub)
    img = make_text_image_bytes(["SignedOCR"])
    b64_img = base64.b64encode(img).decode("ascii")

    with TestClient(app, client=("198.51.100.12", 50000)) as client:
        r_plain = client.post(
            "/v1/ocr",
            content=img,
            headers={"Authorization": f"Bearer {secret}", "Content-Type": "image/png"},
        )
        assert r_plain.status_code == 401
        assert r_plain.json()["detail"] == "需签名认证"

        json_path = "/v1/ocr?model=accurate"
        json_body = json.dumps({"image_base64": b64_img, "sort": False}).encode("utf-8")
        replay_nonce = "nonce-json-fixed-0001"
        json_headers = {"Content-Type": "application/json"}
        json_headers.update(_sign_headers(secret, "POST", json_path, json_body, nonce=replay_nonce))
        assert client.post(json_path, content=json_body, headers=json_headers).status_code == 200
        assert client.post(json_path, content=json_body, headers=json_headers).status_code == 401


def test_ip_allowlist_rate_limiter_and_cache_purge() -> None:
    cfg = Settings(api_key="cidr-secret", allowed_ips="10.10.0.0/16, 192.168.50.5")
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))
    img = make_text_image_bytes(["Allowlist"])

    with TestClient(app, client=("203.0.113.99", 50000)) as blocked:
        assert blocked.post("/v1/ocr", content=img, headers={"X-API-Key": "cidr-secret"}).status_code == 403

    with TestClient(app, client=("10.10.42.8", 50000)) as allowed:
        assert allowed.post("/v1/ocr", content=img, headers={"X-API-Key": "cidr-secret"}).status_code == 200

    # Brute-force ban test in default `builtin` mode
    ban_cfg = Settings(auth_max_failures=3, auth_ban_seconds=600)
    ban_app = create_app(settings=ban_cfg, manager=StubOcrManager(ban_cfg))
    with TestClient(ban_app, client=("198.51.100.44", 50000)) as attacker:
        for _ in range(3):
            assert attacker.post("/v1/ocr", content=img).status_code == 401
        assert attacker.get("/health").status_code == 429

    # Purge tests
    rc = ReplayCache(ttl_seconds=1)
    rc.check_and_store("n1")
    rc._entries["n1"] = time.monotonic() - 1.0
    assert rc.purge_expired() == 1

    ql = IpQuotaLimiter(rpm=60, burst=2)
    assert ql.allow("198.51.100.88") is True
    ql._buckets["198.51.100.88"].updated_at = time.monotonic() - 120.0
    assert ql.purge_expired() == 1

    rl = AuthRateLimiter(max_failures=5, ban_seconds=2, window_seconds=1)
    rl.record_failure("198.51.100.77")
    for st in rl._entries.values():
        st.failures = type(st.failures)([time.monotonic() - 5.0])
    assert rl.purge_expired() == 1
