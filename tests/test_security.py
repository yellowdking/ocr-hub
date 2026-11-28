"""Security tests: mandatory key persistence, route lockdown, HMAC signing, IP allowlist, and rate limiting."""

from __future__ import annotations

import base64
import contextlib
import json
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from conftest import StubOcrManager, make_text_image_bytes
from fastapi.testclient import TestClient

from ocr_hub import __version__
from ocr_hub.app import create_app
from ocr_hub.cli import main as cli_main
from ocr_hub.config import Settings
from ocr_hub.security import AuthRateLimiter, ReplayCache, compute_hmac_signature


def _sign_headers(
    secret: str,
    method: str,
    path_with_query: str,
    body: bytes,
    *,
    timestamp: str | None = None,
    nonce: str | None = None,
) -> dict[str, str]:
    ts = timestamp if timestamp is not None else str(int(time.time()))
    nc = nonce if nonce is not None else secrets.token_hex(16)
    sig = compute_hmac_signature(secret, ts, nc, method, path_with_query, body)
    return {
        "X-OCR-Timestamp": ts,
        "X-OCR-Nonce": nc,
        "X-OCR-Signature": sig,
    }


def test_mandatory_auth_key_generation_persistence_and_cli_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OCR_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("OCR_API_KEY", raising=False)
    monkeypatch.delenv("OCR_ALLOW_ANONYMOUS", raising=False)

    cfg1 = Settings(model_dir=str(tmp_path))
    assert cfg1.host == "127.0.0.1"
    assert cfg1.allow_anonymous is False
    assert cfg1.web_ui is False
    assert cfg1.enable_docs is False

    app1 = create_app(settings=cfg1, manager=StubOcrManager(cfg1))
    key_file = tmp_path / ".api_key"
    assert key_file.is_file()
    generated_key = key_file.read_text(encoding="utf-8").strip()
    assert generated_key.startswith("ocr_")
    assert len(generated_key) >= 40
    assert app1.state.api_key == generated_key

    img = make_text_image_bytes(["KeyPersist"])
    with TestClient(app1) as client:
        err_out = capsys.readouterr().err
        assert f"密钥已生成: {generated_key}" in err_out
        assert client.post("/v1/ocr", content=img).status_code == 401
        r_ok = client.post("/v1/ocr", content=img, headers={"X-API-Key": generated_key})
        assert r_ok.status_code == 200

    # Simulated restart: reuses exact same persisted key without regenerating
    cfg2 = Settings(model_dir=str(tmp_path))
    app2 = create_app(settings=cfg2, manager=StubOcrManager(cfg2))
    assert app2.state.api_key == generated_key
    assert key_file.read_text(encoding="utf-8").strip() == generated_key
    with TestClient(app2) as client2:
        err_out2 = capsys.readouterr().err
        assert "密钥文件:" in err_out2
        assert client2.post("/v1/ocr", content=img, headers={"X-API-Key": generated_key}).status_code == 200

    # `ocr-hub key` CLI prints the exact persisted key cleanly
    assert cli_main(["key"]) == 0
    cli_out = capsys.readouterr()
    assert cli_out.out.strip() == generated_key
    assert cli_out.err == ""

    # Anonymous mode with no key prints "未启用密钥"
    monkeypatch.setenv("OCR_ALLOW_ANONYMOUS", "true")
    assert cli_main(["key"]) == 0
    assert capsys.readouterr().out.strip() == "未启用密钥"


def test_default_route_lockdown_and_loopback_health(tmp_path: Path) -> None:
    cfg = Settings(model_dir=str(tmp_path))
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))
    key = app.state.api_key
    img = make_text_image_bytes(["Lockdown"])

    # External caller: /, /docs, /redoc, /openapi.json -> 404; /v1/health without key -> 401
    with TestClient(app, client=("203.0.113.25", 50000)) as ext_client:
        assert ext_client.get("/").status_code == 404
        assert ext_client.get("/", headers={"X-API-Key": key}).status_code == 404
        assert ext_client.get("/docs").status_code == 404
        assert ext_client.get("/redoc").status_code == 404
        assert ext_client.get("/openapi.json").status_code == 404

        # Unauthenticated liveness probes (/health, /healthz) stay green externally
        assert ext_client.get("/health").status_code == 200
        assert ext_client.get("/health").json() == {"status": "ok"}
        assert ext_client.get("/healthz").status_code == 200

        assert ext_client.get("/v1/health").status_code == 401
        r_ext_health = ext_client.get("/v1/health", headers={"Authorization": f"Bearer {key}"})
        assert r_ext_health.status_code == 200
        assert r_ext_health.json()["version"] == __version__

    # Loopback caller (container HEALTHCHECK): /v1/health -> 200 without key, /v1/ocr still 401
    for loopback_ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        with TestClient(app, client=(loopback_ip, 50000)) as lo_client:
            assert lo_client.get("/v1/health").status_code == 200
            assert lo_client.get("/v1/models").status_code == 401
            assert lo_client.post("/v1/ocr", content=img).status_code == 401


def test_hmac_signing_json_and_multipart_replay_expiry_tamper_and_cli_sign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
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
        # 1. Plain Bearer / X-API-Key rejected when require_signature=True
        r_plain = client.post(
            "/v1/ocr",
            content=img,
            headers={"Authorization": f"Bearer {secret}", "Content-Type": "image/png"},
        )
        assert r_plain.status_code == 401
        assert r_plain.json()["detail"] == "需签名认证"

        r_xkey = client.post(
            "/v1/ocr",
            content=img,
            headers={"X-API-Key": secret, "Content-Type": "image/png"},
        )
        assert r_xkey.status_code == 401
        assert r_xkey.json()["detail"] == "需签名认证"

        # 2. Valid HMAC-signed JSON POST /v1/ocr?model=accurate
        json_path = "/v1/ocr?model=accurate"
        json_body = json.dumps({"image_base64": b64_img, "sort": False}).encode("utf-8")
        replay_nonce = "nonce-json-fixed-0001"
        json_headers = {"Content-Type": "application/json"}
        json_headers.update(
            _sign_headers(secret, "POST", json_path, json_body, nonce=replay_nonce)
        )
        r_json_ok = client.post(json_path, content=json_body, headers=json_headers)
        assert r_json_ok.status_code == 200
        assert stub.calls[-1]["model"] == "accurate"
        assert stub.calls[-1]["sort"] is False

        # 3. Replay attack with identical timestamp + nonce -> 401
        r_replay = client.post(json_path, content=json_body, headers=json_headers)
        assert r_replay.status_code == 401
        assert r_replay.json()["detail"] == "签名无效"

        # 4. Valid HMAC-signed multipart/form-data POST /v1/ocr (verifies Starlette body caching + form())
        mp_req = httpx.Request(
            "POST",
            "http://testserver/v1/ocr",
            files={"file": ("signed.png", img, "image/png")},
            data={"model": "fast", "roi": "4,8,120,60"},
        )
        mp_body = mp_req.read()
        mp_headers = {"Content-Type": mp_req.headers["content-type"]}
        mp_headers.update(_sign_headers(secret, "POST", "/v1/ocr", mp_body))
        r_mp_ok = client.post("/v1/ocr", content=mp_body, headers=mp_headers)
        assert r_mp_ok.status_code == 200
        assert stub.calls[-1]["roi"] == [4, 8, 120, 60]
        assert stub.calls[-1]["size"] == len(img)

        # 5. Expired timestamp -> 401
        old_ts = str(int(time.time()) - 305)
        exp_headers = {"Content-Type": "application/json"}
        exp_headers.update(
            _sign_headers(secret, "POST", json_path, json_body, timestamp=old_ts)
        )
        r_exp = client.post(json_path, content=json_body, headers=exp_headers)
        assert r_exp.status_code == 401
        assert r_exp.json()["detail"] == "签名无效"

        # 6. Tampered body -> 401
        tampered_body = json.dumps({"image_base64": b64_img, "sort": True}).encode("utf-8")
        tamper_headers = {"Content-Type": "application/json"}
        tamper_headers.update(_sign_headers(secret, "POST", json_path, json_body))
        r_tamper = client.post(json_path, content=tampered_body, headers=tamper_headers)
        assert r_tamper.status_code == 401
        assert r_tamper.json()["detail"] == "签名无效"

        # 7. Oversized body with HMAC headers rejected with 413 before hashing
        huge = b"z" * (1024 * 1024 + 128)
        huge_headers = {"Content-Type": "application/octet-stream"}
        huge_headers.update(_sign_headers("wrong-key", "POST", "/v1/ocr", b"tiny"))
        r_huge = client.post("/v1/ocr", content=huge, headers=huge_headers)
        assert r_huge.status_code == 413

        # 8. `ocr-hub run --sign` CLI end-to-end against require_signature=True app
        class _BridgeResp:
            def __init__(self, status: int, payload: bytes) -> None:
                self.status = status
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

        def _fake_urlopen(
            req: urllib.request.Request,
            timeout: float = 10.0,
        ) -> contextlib.AbstractContextManager[_BridgeResp]:
            _ = timeout
            split = urllib.parse.urlsplit(req.full_url)
            target = (split.path or "/") + (f"?{split.query}" if split.query else "")
            hdrs = {k: v for k, v in req.header_items()}
            raw = req.data if isinstance(req.data, bytes) else b""
            resp = client.request(req.get_method(), target, content=raw, headers=hdrs)
            if resp.status_code >= 400:
                msg = Message()
                raise urllib.error.HTTPError(
                    req.full_url,
                    resp.status_code,
                    "HTTP Error",
                    msg,
                    BytesIO(resp.content),
                )
            return contextlib.nullcontext(_BridgeResp(resp.status_code, resp.content))

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        img_path = tmp_path / "cli_sign.png"
        img_path.write_bytes(img)

        assert (
            cli_main(
                [
                    "run",
                    str(img_path),
                    "--url",
                    "http://ocr.internal:18620",
                    "--api-key",
                    secret,
                    "--sign",
                ]
            )
            == 0
        )
        assert capsys.readouterr().out.strip() == "示例文本 Stub 123"

        with pytest.raises(SystemExit):
            cli_main(
                [
                    "run",
                    str(img_path),
                    "--url",
                    "http://ocr.internal:18620",
                    "--api-key",
                    "wrong-secret",
                    "--sign",
                ]
            )
        assert "签名无效" in capsys.readouterr().err


def test_ip_allowlist_cidr_and_loopback_preservation() -> None:
    cfg = Settings(api_key="cidr-secret", allowed_ips="10.10.0.0/16, 192.168.50.5")
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))
    img = make_text_image_bytes(["Allowlist"])

    # Blocked IP gets 403 even with valid API key
    with TestClient(app, client=("203.0.113.99", 50000)) as blocked:
        r_health = blocked.get("/v1/health", headers={"X-API-Key": "cidr-secret"})
        assert r_health.status_code == 403
        assert r_health.json()["detail"] == "禁止访问"
        r_ocr = blocked.post("/v1/ocr", content=img, headers={"X-API-Key": "cidr-secret"})
        assert r_ocr.status_code == 403

    # Allowed subnet & host pass IP gate, still require auth for /v1/ocr
    for allowed_ip in ("10.10.42.8", "192.168.50.5"):
        with TestClient(app, client=(allowed_ip, 50000)) as allowed:
            assert allowed.post("/v1/ocr", content=img).status_code == 401
            assert (
                allowed.post("/v1/ocr", content=img, headers={"X-API-Key": "cidr-secret"}).status_code
                == 200
            )

    # Loopback healthcheck always works even when 127.0.0.1 is omitted from OCR_ALLOWED_IPS
    with TestClient(app, client=("127.0.0.1", 50000)) as loopback:
        assert loopback.get("/v1/health").status_code == 200


def test_auth_rate_limiter_bans_brute_force_ip() -> None:
    cfg = Settings(api_key="rate-secret", auth_max_failures=3, auth_ban_seconds=600)
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))
    img = make_text_image_bytes(["RateLimit"])

    with TestClient(app, client=("198.51.100.44", 50000)) as attacker:
        for _ in range(3):
            assert (
                attacker.post("/v1/ocr", content=img, headers={"X-API-Key": "bad-guess"}).status_code
                == 401
            )

        # 4th attempt is banned with 429 even when supplying the valid key
        r_banned = attacker.post("/v1/ocr", content=img, headers={"X-API-Key": "rate-secret"})
        assert r_banned.status_code == 429
        assert r_banned.json()["detail"] == "请求受限"

    # Other legitimate IPs and loopback remain unaffected
    with TestClient(app, client=("198.51.100.45", 50000)) as legit:
        assert legit.post("/v1/ocr", content=img, headers={"X-API-Key": "rate-secret"}).status_code == 200

    with TestClient(app, client=("127.0.0.1", 50000)) as loopback:
        for _ in range(5):
            assert loopback.post("/v1/ocr", content=img, headers={"X-API-Key": "bad"}).status_code == 401
        assert loopback.get("/v1/health").status_code == 200


def test_hmac_signing_on_chat_completions_and_cache_purge() -> None:
    secret = "hmac-vision-secret-2026"
    cfg = Settings(api_key=secret, require_signature=True, signature_ttl_seconds=300)
    stub = StubOcrManager(cfg)
    app = create_app(settings=cfg, manager=stub)
    img = make_text_image_bytes(["SignedVision"])
    b64_uri = "data:image/png;base64," + base64.b64encode(img).decode("ascii")

    chat_body = json.dumps(
        {
            "model": "fast",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": b64_uri}]}],
        }
    ).encode("utf-8")

    with TestClient(app, client=("198.51.100.88", 50000)) as client:
        # Plain Bearer rejected when require_signature=True
        r_bearer = client.post(
            "/v1/chat/completions",
            content=chat_body,
            headers={"Authorization": f"Bearer {secret}", "Content-Type": "application/json"},
        )
        assert r_bearer.status_code == 401
        assert r_bearer.json()["detail"] == "需签名认证"

        # HMAC-signed OpenAI Vision request succeeds
        hdrs = {"Content-Type": "application/json"}
        hdrs.update(_sign_headers(secret, "POST", "/v1/chat/completions", chat_body))
        r_ok = client.post("/v1/chat/completions", content=chat_body, headers=hdrs)
        assert r_ok.status_code == 200
        assert "Stub" in r_ok.json()["choices"][0]["message"]["content"]

    # Verify ReplayCache and AuthRateLimiter purge_expired reclaim memory
    rc = ReplayCache(ttl_seconds=1)
    assert rc.check_and_store("n1") is True
    assert len(rc) == 1
    rc._entries["n1"] = time.monotonic() - 1.0
    assert rc.purge_expired() == 1
    assert len(rc) == 0

    rl = AuthRateLimiter(max_failures=5, ban_seconds=2, window_seconds=1)
    rl.record_failure("198.51.100.77")
    for st in rl._entries.values():
        st.failures = type(st.failures)([time.monotonic() - 5.0])
    assert rl.purge_expired() == 1
    assert len(rl._entries) == 0
