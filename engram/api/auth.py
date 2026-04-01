"""
API Key authentication and rate limiting for Engram.

Production-ready middleware for B2B API access:
- API key validation via X-API-Key header
- Per-key rate limiting (sliding window)
- Usage tracking for billing
- Configurable via environment variables

Set ENGRAM_AUTH_ENABLED=true to enforce authentication.
Set ENGRAM_API_KEYS=key1,key2,key3 or manage via /api/admin/keys.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

AUTH_ENABLED = os.environ.get("ENGRAM_AUTH_ENABLED", "false").lower() == "true"
RATE_LIMIT_PER_MINUTE = int(os.environ.get("ENGRAM_RATE_LIMIT", "60"))
ADMIN_KEY = os.environ.get("ENGRAM_ADMIN_KEY", "")

# Paths that don't require auth
PUBLIC_PATHS = {"/", "/health", "/docs", "/openapi.json", "/redoc"}


# ---------------------------------------------------------------------------
# API Key Storage (in-memory for now, swap for DB in production)
# ---------------------------------------------------------------------------

@dataclass
class APIKey:
    """An API key with metadata."""
    key_hash: str           # SHA-256 of the actual key
    name: str               # Human-readable name (e.g., "warehouse-alpha-key")
    customer_id: str        # Which customer this key belongs to
    created_at: float = field(default_factory=time.time)
    rate_limit: int = 60    # Requests per minute (per key)
    is_active: bool = True
    scopes: list[str] = field(default_factory=lambda: ["read", "write"])
    usage_count: int = 0    # Total requests made


class KeyStore:
    """In-memory API key store. Replace with DB for production."""

    def __init__(self):
        self._keys: dict[str, APIKey] = {}  # key_hash -> APIKey
        self._load_env_keys()

    def _load_env_keys(self):
        """Load API keys from ENGRAM_API_KEYS env var."""
        env_keys = os.environ.get("ENGRAM_API_KEYS", "")
        if env_keys:
            for raw_key in env_keys.split(","):
                raw_key = raw_key.strip()
                if raw_key:
                    self.add_key(raw_key, name="env-key", customer_id="default")

    @staticmethod
    def hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode()).hexdigest()

    def add_key(
        self, raw_key: str, name: str = "", customer_id: str = "default",
        rate_limit: int = 60, scopes: list[str] = None,
    ) -> APIKey:
        key_hash = self.hash_key(raw_key)
        api_key = APIKey(
            key_hash=key_hash,
            name=name,
            customer_id=customer_id,
            rate_limit=rate_limit,
            scopes=scopes or ["read", "write"],
        )
        self._keys[key_hash] = api_key
        return api_key

    def validate(self, raw_key: str) -> Optional[APIKey]:
        """Validate a raw API key. Returns the APIKey or None."""
        key_hash = self.hash_key(raw_key)
        api_key = self._keys.get(key_hash)
        if api_key and api_key.is_active:
            api_key.usage_count += 1
            return api_key
        return None

    def revoke(self, raw_key: str) -> bool:
        key_hash = self.hash_key(raw_key)
        if key_hash in self._keys:
            self._keys[key_hash].is_active = False
            return True
        return False

    def list_keys(self) -> list[dict]:
        """List all keys (without revealing the actual key)."""
        return [
            {
                "key_hash_prefix": k.key_hash[:12] + "...",
                "name": k.name,
                "customer_id": k.customer_id,
                "is_active": k.is_active,
                "rate_limit": k.rate_limit,
                "scopes": k.scopes,
                "usage_count": k.usage_count,
                "created_at": k.created_at,
            }
            for k in self._keys.values()
        ]

    def generate_key(self, name: str, customer_id: str, rate_limit: int = 60) -> str:
        """Generate a new API key and store it. Returns the raw key."""
        raw_key = f"engram_{secrets.token_urlsafe(32)}"
        self.add_key(raw_key, name=name, customer_id=customer_id, rate_limit=rate_limit)
        return raw_key


# Global store
key_store = KeyStore()


# ---------------------------------------------------------------------------
# Rate Limiter (sliding window)
# ---------------------------------------------------------------------------

class RateLimiter:
    """Sliding window rate limiter per API key."""

    def __init__(self):
        self._windows: dict[str, list[float]] = defaultdict(list)

    def check(self, key_hash: str, limit: int) -> tuple[bool, int]:
        """
        Check if the key is within its rate limit.
        Returns (allowed, remaining_requests).
        """
        now = time.time()
        window_start = now - 60.0  # 1-minute window

        # Clean old entries
        self._windows[key_hash] = [
            t for t in self._windows[key_hash] if t > window_start
        ]

        current = len(self._windows[key_hash])

        if current >= limit:
            return False, 0

        self._windows[key_hash].append(now)
        return True, limit - current - 1


rate_limiter = RateLimiter()


# ---------------------------------------------------------------------------
# Auth Middleware
# ---------------------------------------------------------------------------

class AuthMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware that:
    1. Checks for X-API-Key header
    2. Validates the key
    3. Applies rate limiting
    4. Adds key info to request state
    """

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        # Skip auth for public paths
        if path in PUBLIC_PATHS or not AUTH_ENABLED:
            response = await call_next(request)
            return response

        # Extract API key
        api_key_header = request.headers.get("X-API-Key")

        if not api_key_header:
            return JSONResponse(
                status_code=401,
                content={
                    "error": "unauthorized",
                    "message": "Missing X-API-Key header. Get your API key at https://engram.ai/dashboard",
                },
            )

        # Validate key
        api_key = key_store.validate(api_key_header)
        if not api_key:
            return JSONResponse(
                status_code=401,
                content={
                    "error": "invalid_key",
                    "message": "Invalid or revoked API key.",
                },
            )

        # Rate limit check
        allowed, remaining = rate_limiter.check(
            api_key.key_hash, api_key.rate_limit
        )

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limited",
                    "message": f"Rate limit exceeded. Max {api_key.rate_limit} requests/minute.",
                },
                headers={
                    "X-RateLimit-Limit": str(api_key.rate_limit),
                    "X-RateLimit-Remaining": "0",
                    "Retry-After": "60",
                },
            )

        # Add key info to request state
        request.state.api_key = api_key
        request.state.customer_id = api_key.customer_id

        # Process request
        response = await call_next(request)

        # Add rate limit headers
        response.headers["X-RateLimit-Limit"] = str(api_key.rate_limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)

        return response


# ---------------------------------------------------------------------------
# Admin endpoints (add to app via include_router)
# ---------------------------------------------------------------------------

from fastapi import APIRouter

admin_router = APIRouter(prefix="/api/admin", tags=["admin"])


def _check_admin(request: Request):
    """Verify admin key for admin endpoints."""
    if not ADMIN_KEY:
        raise HTTPException(403, "Admin key not configured (set ENGRAM_ADMIN_KEY)")
    admin_header = request.headers.get("X-Admin-Key")
    if admin_header != ADMIN_KEY:
        raise HTTPException(403, "Invalid admin key")


@admin_router.post("/keys/generate")
async def generate_api_key(request: Request, name: str, customer_id: str, rate_limit: int = 60):
    """Generate a new API key for a customer."""
    _check_admin(request)
    raw_key = key_store.generate_key(name, customer_id, rate_limit)
    return {
        "api_key": raw_key,
        "name": name,
        "customer_id": customer_id,
        "rate_limit": rate_limit,
        "message": "Store this key securely — it cannot be retrieved later.",
    }


@admin_router.get("/keys")
async def list_api_keys(request: Request):
    """List all API keys (hashed, not raw)."""
    _check_admin(request)
    return {"keys": key_store.list_keys()}


@admin_router.post("/keys/revoke")
async def revoke_api_key(request: Request, api_key: str):
    """Revoke an API key."""
    _check_admin(request)
    revoked = key_store.revoke(api_key)
    if revoked:
        return {"status": "revoked"}
    raise HTTPException(404, "Key not found")
