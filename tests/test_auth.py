"""Tests for API key authentication and rate limiting."""

import os
import time
from unittest.mock import patch

import pytest

from engram.api.auth import KeyStore, RateLimiter, key_store


# ---------------------------------------------------------------------------
# KeyStore tests
# ---------------------------------------------------------------------------

class TestKeyStore:
    def test_generate_key(self):
        store = KeyStore()
        raw_key = store.generate_key("test-key", "customer-1")
        assert raw_key.startswith("engram_")
        assert len(raw_key) > 20

    def test_validate_good_key(self):
        store = KeyStore()
        raw_key = store.generate_key("test-key", "customer-1")
        api_key = store.validate(raw_key)
        assert api_key is not None
        assert api_key.customer_id == "customer-1"
        assert api_key.name == "test-key"

    def test_validate_bad_key(self):
        store = KeyStore()
        assert store.validate("bogus-key-123") is None

    def test_validate_revoked_key(self):
        store = KeyStore()
        raw_key = store.generate_key("test-key", "customer-1")
        store.revoke(raw_key)
        assert store.validate(raw_key) is None

    def test_usage_tracking(self):
        store = KeyStore()
        raw_key = store.generate_key("test-key", "customer-1")
        for _ in range(5):
            store.validate(raw_key)
        api_key = store.validate(raw_key)
        assert api_key.usage_count == 6  # 5 + 1

    def test_list_keys_no_raw_exposure(self):
        store = KeyStore()
        store.generate_key("test-key", "customer-1")
        keys = store.list_keys()
        assert len(keys) == 1
        assert "key_hash_prefix" in keys[0]
        assert keys[0]["key_hash_prefix"].endswith("...")
        assert "test-key" == keys[0]["name"]

    def test_add_key_with_custom_rate_limit(self):
        store = KeyStore()
        raw_key = store.generate_key("premium", "customer-2", rate_limit=1000)
        api_key = store.validate(raw_key)
        assert api_key.rate_limit == 1000

    def test_env_keys_loaded(self):
        with patch.dict(os.environ, {"ENGRAM_API_KEYS": "key1,key2,key3"}):
            store = KeyStore()
            assert store.validate("key1") is not None
            assert store.validate("key2") is not None
            assert store.validate("key3") is not None
            assert store.validate("key4") is None

    def test_hash_is_deterministic(self):
        assert KeyStore.hash_key("hello") == KeyStore.hash_key("hello")
        assert KeyStore.hash_key("hello") != KeyStore.hash_key("world")


# ---------------------------------------------------------------------------
# RateLimiter tests
# ---------------------------------------------------------------------------

class TestRateLimiter:
    def test_allows_under_limit(self):
        limiter = RateLimiter()
        allowed, remaining = limiter.check("key1", limit=10)
        assert allowed is True
        assert remaining == 9

    def test_blocks_over_limit(self):
        limiter = RateLimiter()
        for _ in range(10):
            limiter.check("key1", limit=10)
        allowed, remaining = limiter.check("key1", limit=10)
        assert allowed is False
        assert remaining == 0

    def test_different_keys_independent(self):
        limiter = RateLimiter()
        for _ in range(10):
            limiter.check("key1", limit=10)
        # key2 should still work
        allowed, _ = limiter.check("key2", limit=10)
        assert allowed is True

    def test_window_resets(self):
        limiter = RateLimiter()
        # Fill up the limit
        for _ in range(5):
            limiter.check("key1", limit=5)
        # Blocked
        allowed, _ = limiter.check("key1", limit=5)
        assert allowed is False

        # Simulate time passing (hack the timestamps)
        limiter._windows["key1"] = [time.time() - 120]  # 2 min ago
        allowed, remaining = limiter.check("key1", limit=5)
        assert allowed is True
        assert remaining == 4  # old entry cleaned, only new one counts


# ---------------------------------------------------------------------------
# Middleware integration tests
# ---------------------------------------------------------------------------

class TestAuthMiddleware:
    """Test auth middleware with a real FastAPI test client."""

    def _make_app(self, auth_enabled=True):
        """Create a test app with auth middleware."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from engram.api.auth import AuthMiddleware, KeyStore

        test_store = KeyStore()
        test_key = test_store.generate_key("test", "customer-1")

        app = FastAPI()

        @app.get("/health")
        async def health():
            return {"status": "ok"}

        @app.get("/api/data")
        async def data():
            return {"data": "secret"}

        # Patch the global state
        import engram.api.auth as auth_mod
        original_enabled = auth_mod.AUTH_ENABLED
        original_store = auth_mod.key_store
        auth_mod.AUTH_ENABLED = auth_enabled
        auth_mod.key_store = test_store

        app.add_middleware(AuthMiddleware)
        client = TestClient(app)

        return client, test_key, auth_mod, original_enabled, original_store

    def _cleanup(self, auth_mod, original_enabled, original_store):
        auth_mod.AUTH_ENABLED = original_enabled
        auth_mod.key_store = original_store

    def test_public_paths_no_auth_needed(self):
        client, key, mod, orig_e, orig_s = self._make_app(auth_enabled=True)
        resp = client.get("/health")
        assert resp.status_code == 200
        self._cleanup(mod, orig_e, orig_s)

    def test_protected_path_requires_key(self):
        client, key, mod, orig_e, orig_s = self._make_app(auth_enabled=True)
        resp = client.get("/api/data")
        assert resp.status_code == 401
        assert "X-API-Key" in resp.json()["message"]
        self._cleanup(mod, orig_e, orig_s)

    def test_valid_key_grants_access(self):
        client, key, mod, orig_e, orig_s = self._make_app(auth_enabled=True)
        resp = client.get("/api/data", headers={"X-API-Key": key})
        assert resp.status_code == 200
        assert resp.json()["data"] == "secret"
        assert "X-RateLimit-Limit" in resp.headers
        self._cleanup(mod, orig_e, orig_s)

    def test_invalid_key_rejected(self):
        client, key, mod, orig_e, orig_s = self._make_app(auth_enabled=True)
        resp = client.get("/api/data", headers={"X-API-Key": "bogus"})
        assert resp.status_code == 401
        self._cleanup(mod, orig_e, orig_s)

    def test_auth_disabled_allows_all(self):
        client, key, mod, orig_e, orig_s = self._make_app(auth_enabled=False)
        resp = client.get("/api/data")
        assert resp.status_code == 200
        self._cleanup(mod, orig_e, orig_s)

    def test_rate_limit_headers_present(self):
        client, key, mod, orig_e, orig_s = self._make_app(auth_enabled=True)
        resp = client.get("/api/data", headers={"X-API-Key": key})
        assert "X-RateLimit-Limit" in resp.headers
        assert "X-RateLimit-Remaining" in resp.headers
        self._cleanup(mod, orig_e, orig_s)
