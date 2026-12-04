"""Core security primitives for OCR Hub: built-in `OHP-v1` protocol, rate quotas, and HMAC verification."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

from ocr_hub.config import AuthMode, Settings

__all__ = [
    "OHP_PROTOCOL_KEY",
    "OHP_VERSION",
    "AuthRateLimiter",
    "IpAllowlist",
    "IpConcurrencyLimiter",
    "IpQuotaLimiter",
    "ReplayCache",
    "TrustedProxyExtractor",
    "compute_handshake_proof",
    "compute_hmac_signature",
    "derive_session_key",
    "is_loopback_ip",
    "issue_ohp_ticket",
    "resolve_api_key",
    "resolve_auth_config",
    "verify_handshake_proof",
    "verify_hmac_signature",
    "verify_ohp_ticket",
]

OHP_VERSION = "OHP-v1"
OHP_PROTOCOL_KEY = b"ocr-hub-protocol-v1:9f4c2e7a1b8d3065e4a9c7d2f1803b56"
_HEX_CHARS = frozenset("0123456789abcdef")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._/-]{1,64}$")
_SAFE_NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
_IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def resolve_api_key(settings: Settings) -> tuple[str, Path | None, bool]:
    """Resolve effective API key when running in explicit `key` mode."""
    explicit_key = settings.api_key.strip()
    if explicit_key:
        return (explicit_key, None, False)

    if settings.allow_anonymous or settings.auth_mode == "none":
        return ("", None, False)

    base_dir = (
        Path(settings.model_dir.strip()).expanduser()
        if settings.model_dir.strip()
        else (Path.home() / ".cache" / "ocr-hub")
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    key_path = base_dir / ".api_key"

    if key_path.is_file():
        with contextlib.suppress(OSError, UnicodeDecodeError):
            existing = key_path.read_text(encoding="utf-8").strip()
            if existing:
                return (existing, key_path, False)

    generated = "ocr_" + secrets.token_urlsafe(32)
    for attempt in range(2):
        try:
            fd = os.open(str(key_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                payload = f"{generated}\n".encode()
                view = memoryview(payload)
                written = 0
                while written < len(view):
                    written += os.write(fd, view[written:])
            finally:
                os.close(fd)
            with contextlib.suppress(OSError):
                os.chmod(key_path, 0o600)
            return (generated, key_path, True)
        except FileExistsError:
            for _ in range(20):
                with contextlib.suppress(OSError, UnicodeDecodeError):
                    existing = key_path.read_text(encoding="utf-8").strip()
                    if existing:
                        return (existing, key_path, False)
                time.sleep(0.01)
            if attempt == 0:
                with contextlib.suppress(OSError):
                    key_path.unlink(missing_ok=True)
                continue
            raise RuntimeError(f"Unable to resolve API key at {key_path}")

    return (generated, key_path, True)


def resolve_auth_config(settings: Settings) -> tuple[AuthMode, str, Path | None, bool]:
    """Resolve effective `(auth_mode, active_api_key, key_path, created_key)`."""
    if settings.allow_anonymous or settings.auth_mode == "none":
        return ("none", "", None, False)
    if settings.api_key.strip():
        return ("key", settings.api_key.strip(), None, False)
    if settings.auth_mode == "key":
        key, key_path, created = resolve_api_key(settings)
        return ("key", key, key_path, created)
    return ("builtin", "", None, False)


def _parse_ip(ip_str: str | None) -> _IPAddress | None:
    if not ip_str or not isinstance(ip_str, str):
        return None
    cleaned = ip_str.strip()
    if not cleaned:
        return None
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def is_loopback_ip(ip_str: str | None) -> bool:
    """Return True if ip_str parses as a loopback IPv4 or IPv6 address."""
    addr = _parse_ip(ip_str)
    return bool(addr is not None and addr.is_loopback)


def _normalize_ipv6_prefix(addr: _IPAddress) -> str:
    if isinstance(addr, ipaddress.IPv6Address):
        net = ipaddress.IPv6Network((addr, 64), strict=False)
        return f"{net.network_address}/64"
    return str(addr)


def _normalize_ticket_ip(ip_str: str | None) -> str:
    if not ip_str or not isinstance(ip_str, str):
        return "uds"
    cleaned = ip_str.strip()
    if not cleaned:
        return "uds"
    if cleaned == "testclient":
        return "loopback"
    parsed = _parse_ip(cleaned)
    if parsed is not None:
        return "loopback" if parsed.is_loopback else _normalize_ipv6_prefix(parsed)
    return cleaned


def compute_handshake_proof(
    ts: int | str,
    client_nonce: str,
    client_name: str = "ocr-hub-sdk/1",
) -> str:
    """Compute Stage-1 `OHP-v1` client handshake proof (`X-OCR-Proof`)."""
    msg = f"{OHP_VERSION}|handshake|{int(ts)}|{client_nonce}|{client_name}"
    return hmac.new(OHP_PROTOCOL_KEY, msg.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_handshake_proof(
    *,
    ts: int,
    client_nonce: str,
    client_name: str,
    proof: str,
) -> bool:
    """Validate format and HMAC proof for a Stage-1 `OHP-v1` handshake request."""
    if not _SAFE_NONCE_RE.match(client_nonce):
        return False
    if not _SAFE_TOKEN_RE.match(client_name):
        return False
    clean_proof = (proof or "").strip().lower()
    if len(clean_proof) != 64 or not all(ch in _HEX_CHARS for ch in clean_proof):
        return False
    expected = compute_handshake_proof(ts, client_nonce, client_name)
    return hmac.compare_digest(expected, clean_proof)


def derive_session_key(client_nonce: str, server_nonce: str) -> str:
    """Derive Stage-2 `OHP-v1` session HMAC key from `(client_nonce, server_nonce)`."""
    msg = f"{OHP_VERSION}|session|{client_nonce}|{server_nonce}"
    return hmac.new(OHP_PROTOCOL_KEY, msg.encode("utf-8"), hashlib.sha256).hexdigest()


def issue_ohp_ticket(
    server_secret: bytes,
    *,
    client_nonce: str,
    server_nonce: str,
    exp: int,
    client_ip: str | None,
) -> str:
    """Issue a stateless IP-bound signed `OHP-v1` session ticket."""
    ip_tag = _normalize_ticket_ip(client_ip)
    payload = f"v1.{int(exp)}.{client_nonce}.{server_nonce}"
    mac = hmac.new(
        server_secret,
        f"{payload}|{ip_tag}".encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload}.{mac}"


def verify_ohp_ticket(
    server_secret: bytes,
    ticket: str,
    *,
    client_ip: str | None,
    now_ts: int | None = None,
) -> tuple[str, str, bool] | None:
    """Verify stateless `OHP-v1` ticket.

    Returns `(client_nonce, server_nonce, is_expired)` when the server MAC & IP match,
    or `None` when forged / malformed / wrong IP.
    """
    if not ticket or not isinstance(ticket, str):
        return None
    parts = ticket.strip().split(".")
    if len(parts) != 5 or parts[0] != "v1":
        return None
    _, exp_raw, client_nonce, server_nonce, mac = parts
    if not (_SAFE_NONCE_RE.match(client_nonce) and _SAFE_NONCE_RE.match(server_nonce)):
        return None
    clean_mac = mac.lower()
    if len(clean_mac) != 64 or not all(ch in _HEX_CHARS for ch in clean_mac):
        return None
    try:
        exp = int(exp_raw, 10)
    except ValueError:
        return None

    ip_tag = _normalize_ticket_ip(client_ip)
    payload = f"v1.{exp}.{client_nonce}.{server_nonce}"
    expected_mac = hmac.new(
        server_secret,
        f"{payload}|{ip_tag}".encode(),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected_mac, clean_mac):
        return None

    eff_now = int(time.time()) if now_ts is None else int(now_ts)
    return (client_nonce, server_nonce, eff_now > exp)


def _parse_cidr_networks(raw_cidrs: str) -> tuple[_IPNetwork, ...]:
    networks: list[_IPNetwork] = []
    for item in (raw_cidrs or "").split(","):
        token = item.strip()
        if not token:
            continue
        net = ipaddress.ip_network(token, strict=False)
        if (
            isinstance(net, ipaddress.IPv6Network)
            and net.network_address.ipv4_mapped is not None
            and net.prefixlen >= 96
        ):
            net = ipaddress.IPv4Network(
                (net.network_address.ipv4_mapped, net.prefixlen - 96),
                strict=False,
            )
        networks.append(net)
    return tuple(networks)


class TrustedProxyExtractor:
    """Resolve client IP from X-Forwarded-For / X-Real-IP only when peer is a trusted proxy."""

    def __init__(self, raw_cidrs: str) -> None:
        self._networks: tuple[_IPNetwork, ...] = _parse_cidr_networks(raw_cidrs)

    @property
    def enabled(self) -> bool:
        return bool(self._networks)

    def is_trusted(self, ip_str: str | None) -> bool:
        if not self._networks:
            return False
        addr = _parse_ip(ip_str)
        if addr is None:
            return False
        return any(addr.version == net.version and addr in net for net in self._networks)

    def extract(
        self,
        peer_ip: str | None,
        x_forwarded_for: str = "",
        x_real_ip: str = "",
    ) -> str | None:
        if not self._networks or not self.is_trusted(peer_ip):
            return peer_ip

        if x_forwarded_for:
            for part in reversed(x_forwarded_for.split(",")):
                addr = _parse_ip(part)
                if addr is None:
                    continue
                addr_str = str(addr)
                if not self.is_trusted(addr_str):
                    return addr_str

        if x_real_ip:
            real_addr = _parse_ip(x_real_ip)
            if real_addr is not None:
                real_str = str(real_addr)
                if not self.is_trusted(real_str):
                    return real_str

        return peer_ip


class IpAllowlist:
    """CIDR/IP allowlist matcher that always permits loopback addresses."""

    def __init__(self, raw_cidrs: str) -> None:
        self._networks: tuple[_IPNetwork, ...] = _parse_cidr_networks(raw_cidrs)

    @property
    def enabled(self) -> bool:
        return bool(self._networks)

    def is_allowed(self, ip_str: str | None) -> bool:
        if not self._networks:
            return True
        if is_loopback_ip(ip_str):
            return True
        addr = _parse_ip(ip_str)
        if addr is None:
            return False
        return any(addr.version == net.version and addr in net for net in self._networks)


def _normalize_client_key(ip_str: str | None) -> str | None:
    if ip_str is None or not isinstance(ip_str, str):
        return "uds"
    cleaned = ip_str.strip()
    if not cleaned:
        return "uds"
    if cleaned == "testclient":
        return None
    parsed = _parse_ip(cleaned)
    if parsed is not None:
        if parsed.is_loopback:
            return None
        return _normalize_ipv6_prefix(parsed)
    return cleaned


@dataclass
class _IpAuthState:
    failures: deque[float] = field(default_factory=deque)
    banned_until: float = 0.0


class AuthRateLimiter:
    """Thread-safe sliding-window authentication failure limiter and temporary IP banner."""

    def __init__(
        self,
        max_failures: int = 10,
        ban_seconds: int = 600,
        window_seconds: int = 60,
        max_tracked_ips: int = 4096,
    ) -> None:
        self._max_failures = max_failures
        self._ban_seconds = ban_seconds
        self._window_seconds = max(1, window_seconds)
        self._max_tracked_ips = max(1, max_tracked_ips)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _IpAuthState] = OrderedDict()

    def _disabled(self) -> bool:
        return self._max_failures <= 0 or self._ban_seconds <= 0

    def is_banned(self, ip_str: str | None) -> bool:
        if self._disabled():
            return False
        key = _normalize_client_key(ip_str)
        if key is None:
            return False

        now = time.monotonic()
        with self._lock:
            state = self._entries.get(key)
            if state is None:
                return False
            if state.banned_until > now:
                return True
            state.banned_until = 0.0
            cutoff = now - self._window_seconds
            while state.failures and state.failures[0] <= cutoff:
                state.failures.popleft()
            if not state.failures:
                self._entries.pop(key, None)
            return False

    def _purge_expired_locked(self, now: float) -> int:
        cutoff = now - self._window_seconds
        stale_keys: list[str] = []
        for k, st in self._entries.items():
            if st.banned_until > now:
                continue
            st.banned_until = 0.0
            while st.failures and st.failures[0] <= cutoff:
                st.failures.popleft()
            if not st.failures:
                stale_keys.append(k)
        for k in stale_keys:
            self._entries.pop(k, None)
        return len(stale_keys)

    def record_failure(self, ip_str: str | None) -> bool:
        if self._disabled():
            return False
        key = _normalize_client_key(ip_str)
        if key is None:
            return False

        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            state = self._entries.get(key)
            if state is not None:
                self._entries.move_to_end(key)
                if state.banned_until > now:
                    return True
                state.banned_until = 0.0
            else:
                if len(self._entries) >= self._max_tracked_ips:
                    self._purge_expired_locked(now)
                while len(self._entries) >= self._max_tracked_ips:
                    evict_key = next(
                        (k for k, st in self._entries.items() if st.banned_until <= now),
                        None,
                    )
                    if evict_key is not None:
                        self._entries.pop(evict_key, None)
                    else:
                        self._entries.popitem(last=False)
                state = _IpAuthState()
                self._entries[key] = state

            while state.failures and state.failures[0] <= cutoff:
                state.failures.popleft()
            state.failures.append(now)

            if len(state.failures) >= self._max_failures:
                state.banned_until = now + self._ban_seconds
                state.failures.clear()
                return True
            return False

    def record_success(self, ip_str: str | None) -> None:
        if self._disabled():
            return
        key = _normalize_client_key(ip_str)
        if key is None:
            return
        now = time.monotonic()
        with self._lock:
            state = self._entries.get(key)
            if state is not None and state.banned_until <= now:
                self._entries.pop(key, None)

    def purge_expired(self) -> int:
        if self._disabled():
            return 0
        now = time.monotonic()
        with self._lock:
            return self._purge_expired_locked(now)


@dataclass(slots=True)
class _TokenBucket:
    tokens: float
    updated_at: float


class IpQuotaLimiter:
    """Thread-safe bounded per-IP token-bucket rate limiter (loopback exempted)."""

    def __init__(
        self,
        rpm: int = 30,
        burst: int = 10,
        max_tracked_ips: int = 4096,
    ) -> None:
        self._rpm = rpm
        self._capacity = float(max(1, burst))
        self._refill_per_sec = float(rpm) / 60.0 if rpm > 0 else 0.0
        self._max_tracked_ips = max(1, max_tracked_ips)
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, _TokenBucket] = OrderedDict()

    def allow(self, ip_str: str | None) -> bool:
        if self._rpm <= 0:
            return True
        key = _normalize_client_key(ip_str)
        if key is None:
            return True

        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                while len(self._buckets) >= self._max_tracked_ips:
                    self._buckets.popitem(last=False)
                self._buckets[key] = _TokenBucket(tokens=self._capacity - 1.0, updated_at=now)
                return True

            self._buckets.move_to_end(key)
            elapsed = max(0.0, now - bucket.updated_at)
            bucket.tokens = min(self._capacity, bucket.tokens + elapsed * self._refill_per_sec)
            bucket.updated_at = now
            if bucket.tokens < 1.0:
                return False
            bucket.tokens -= 1.0
            return True

    def purge_expired(self) -> int:
        if self._rpm <= 0 or self._refill_per_sec <= 0:
            return 0
        now = time.monotonic()
        idle_full_sec = (self._capacity / self._refill_per_sec) + 60.0
        removed = 0
        with self._lock:
            while self._buckets:
                _, oldest = next(iter(self._buckets.items()))
                if (now - oldest.updated_at) >= idle_full_sec:
                    self._buckets.popitem(last=False)
                    removed += 1
                else:
                    break
        return removed


class IpConcurrencyLimiter:
    """Thread-safe per-IP concurrent inference cap to protect the global OCR queue."""

    def __init__(self, max_inflight: int = 2) -> None:
        self._max_inflight = max_inflight
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    @contextlib.contextmanager
    def guard(self, ip_str: str | None):
        if self._max_inflight <= 0:
            yield True
            return
        key = _normalize_client_key(ip_str)
        if key is None:
            yield True
            return

        with self._lock:
            cur = self._counts.get(key, 0)
            if cur >= self._max_inflight:
                acquired = False
            else:
                self._counts[key] = cur + 1
                acquired = True

        try:
            yield acquired
        finally:
            if acquired:
                with self._lock:
                    rem = self._counts.get(key, 1) - 1
                    if rem <= 0:
                        self._counts.pop(key, None)
                    else:
                        self._counts[key] = rem


class ReplayCache:
    """Thread-safe bounded TTL cache for HMAC request nonces."""

    def __init__(self, ttl_seconds: int = 300, max_entries: int = 8192) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, float] = OrderedDict()

    def check_and_store(self, nonce_key: str) -> bool:
        if not nonce_key:
            return False
        if self._ttl_seconds <= 0:
            return True

        now = time.monotonic()
        with self._lock:
            while self._entries:
                _, oldest_exp = next(iter(self._entries.items()))
                if oldest_exp <= now:
                    self._entries.popitem(last=False)
                else:
                    break

            existing_exp = self._entries.get(nonce_key)
            if existing_exp is not None and existing_exp > now:
                return False
            if existing_exp is not None:
                self._entries.pop(nonce_key, None)

            while len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)

            self._entries[nonce_key] = now + self._ttl_seconds
            return True

    def purge_expired(self) -> int:
        if self._ttl_seconds <= 0:
            return 0
        now = time.monotonic()
        removed = 0
        with self._lock:
            while self._entries:
                _, oldest_exp = next(iter(self._entries.items()))
                if oldest_exp <= now:
                    self._entries.popitem(last=False)
                    removed += 1
                else:
                    break
        return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def compute_hmac_signature(
    secret: str,
    timestamp: str | int,
    nonce: str,
    method: str,
    path_with_query: str,
    body: bytes,
) -> str:
    """Compute lowercase hex HMAC-SHA256 signature for an HTTP request."""
    body_hash = hashlib.sha256(body).hexdigest()
    canonical = f"{timestamp}\n{nonce}\n{method.upper()}\n{path_with_query}\n{body_hash}"
    return hmac.new(
        secret.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_hmac_signature(
    secret: str,
    *,
    timestamp: str,
    nonce: str,
    signature: str,
    method: str,
    path_with_query: str,
    body: bytes,
    ttl_seconds: int = 300,
    replay_cache: ReplayCache | None = None,
    now_ts: int | None = None,
) -> bool:
    """Verify request HMAC-SHA256 signature, timestamp window, and optional replay cache."""
    if not secret or ttl_seconds < 0:
        return False
    if not isinstance(timestamp, (str, int)) or isinstance(timestamp, bool):
        return False

    ts_raw = str(timestamp).strip()
    if not ts_raw or not ts_raw.isascii():
        return False
    try:
        ts = int(ts_raw, 10)
    except ValueError:
        return False
    if str(ts) != ts_raw:
        return False

    eff_now = int(time.time()) if now_ts is None else int(now_ts)
    if abs(eff_now - ts) > ttl_seconds:
        return False

    if not isinstance(nonce, str):
        return False
    clean_nonce = nonce.strip()
    if not (8 <= len(clean_nonce) <= 128) or "\n" in clean_nonce or "\r" in clean_nonce:
        return False

    if not isinstance(signature, str):
        return False
    clean_sig = signature.strip().lower()
    if len(clean_sig) != 64 or not all(ch in _HEX_CHARS for ch in clean_sig):
        return False

    expected = compute_hmac_signature(
        secret,
        ts,
        clean_nonce,
        method,
        path_with_query,
        body,
    )
    if not hmac.compare_digest(expected, clean_sig):
        return False

    if replay_cache is not None:
        secret_scope = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]
        return replay_cache.check_and_store(f"{secret_scope}:{ts}:{clean_nonce}")
    return True
