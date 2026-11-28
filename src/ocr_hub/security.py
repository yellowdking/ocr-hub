"""Core security primitives for OCR Hub."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import ipaddress
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

from ocr_hub.config import Settings

__all__ = [
    "AuthRateLimiter",
    "IpAllowlist",
    "ReplayCache",
    "compute_hmac_signature",
    "is_loopback_ip",
    "resolve_api_key",
    "verify_hmac_signature",
]

_HEX_CHARS = frozenset("0123456789abcdef")
_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
_IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def resolve_api_key(settings: Settings) -> tuple[str, Path | None, bool]:
    """Resolve effective API key, generating and persisting one if needed."""
    explicit_key = settings.api_key.strip()
    if explicit_key:
        return (explicit_key, None, False)

    if settings.allow_anonymous:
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
    tmp_path = base_dir / f".api_key.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, f"{generated}\n".encode())
        finally:
            os.close(fd)
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, key_path)
        with contextlib.suppress(OSError):
            os.chmod(key_path, 0o600)
    finally:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()

    return (generated, key_path, True)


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


class IpAllowlist:
    """CIDR/IP allowlist matcher that always permits loopback addresses."""

    def __init__(self, raw_cidrs: str) -> None:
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
        self._networks: tuple[_IPNetwork, ...] = tuple(networks)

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


@dataclass
class _IpAuthState:
    failures: deque[float] = field(default_factory=deque)
    banned_until: float = 0.0


def _normalize_client_key(ip_str: str | None) -> str | None:
    if not ip_str or not isinstance(ip_str, str):
        return None
    cleaned = ip_str.strip()
    if not cleaned:
        return None
    parsed = _parse_ip(cleaned)
    if parsed is not None:
        if parsed.is_loopback:
            return None
        return str(parsed)
    return cleaned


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
                while len(self._entries) >= self._max_tracked_ips:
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
        """Evict expired failure windows and expired IP bans to bound memory."""
        if self._disabled():
            return 0
        now = time.monotonic()
        cutoff = now - self._window_seconds
        removed = 0
        with self._lock:
            stale_keys: list[str] = []
            for key, state in self._entries.items():
                if state.banned_until > now:
                    continue
                state.banned_until = 0.0
                while state.failures and state.failures[0] <= cutoff:
                    state.failures.popleft()
                if not state.failures:
                    stale_keys.append(key)
            for key in stale_keys:
                self._entries.pop(key, None)
                removed += 1
        return removed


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
        """Evict all expired nonces from the replay cache."""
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

    if abs(int(time.time()) - ts) > ttl_seconds:
        return False

    if not isinstance(nonce, str):
        return False
    clean_nonce = nonce.strip()
    if not (8 <= len(clean_nonce) <= 128) or "\n" in clean_nonce or "\r" in clean_nonce:
        return False

    if not isinstance(signature, str):
        return False
    clean_sig = signature.strip().lower()
    if not clean_sig or not all(ch in _HEX_CHARS for ch in clean_sig):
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
        return replay_cache.check_and_store(f"{ts}:{clean_nonce}")
    return True
