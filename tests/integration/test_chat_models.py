"""Integration tests for model selection + user chat preferences (TKT-016).

The chat feature is activated by patching CHAT_ENABLED=True on the test
settings singleton before each request.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


def _chat_enabled_settings(base_settings):
    """Mutate test settings to enable chat with a fixed allowed-models list."""
    base_settings.CHAT_ENABLED = True
    base_settings.CHAT_ALLOWED_MODELS = [
        "anthropic:claude-sonnet-4-5",
        "google-gla:gemini-2.5-flash",
        "anthropic:claude-haiku-4-5",
    ]
    base_settings.CHAT_DEFAULT_MODEL = "anthropic:claude-sonnet-4-5"
    return base_settings


# ---------------------------------------------------------------------------
# GET /api/v1/chat/models
# ---------------------------------------------------------------------------


class TestListModels:
    """GET /api/v1/chat/models"""

    async def test_list_models_returns_allowed(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Response contains exactly the models in CHAT_ALLOWED_MODELS."""
        _chat_enabled_settings(test_settings)

        response = await client.get(
            "/api/v1/chat/models",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        returned_specs = {m["spec"] for m in data["models"]}
        assert returned_specs == set(test_settings.CHAT_ALLOWED_MODELS)

    async def test_list_models_marks_default(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """The model matching CHAT_DEFAULT_MODEL has is_default=True."""
        _chat_enabled_settings(test_settings)

        response = await client.get(
            "/api/v1/chat/models",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        default_model = test_settings.CHAT_DEFAULT_MODEL
        default_items = [m for m in data["models"] if m["is_default"]]
        assert len(default_items) == 1
        assert default_items[0]["spec"] == default_model
        assert data["default"] == default_model

    async def test_list_models_includes_display_metadata(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Each model entry has display_name, provider, supports_vision, supports_thinking."""
        _chat_enabled_settings(test_settings)

        response = await client.get(
            "/api/v1/chat/models",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        for m in response.json()["models"]:
            assert "display_name" in m
            assert "provider" in m
            assert "supports_vision" in m
            assert "supports_thinking" in m

    async def test_list_models_includes_pricing_fields(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Each model entry includes input_price_per_mtok and output_price_per_mtok."""
        _chat_enabled_settings(test_settings)

        response = await client.get(
            "/api/v1/chat/models",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        for m in response.json()["models"]:
            assert "input_price_per_mtok" in m
            assert "output_price_per_mtok" in m

    async def test_list_models_pricing_values_for_known_models(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Known models return correct pricing data from the registry."""
        _chat_enabled_settings(test_settings)

        response = await client.get(
            "/api/v1/chat/models",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        by_spec = {m["spec"]: m for m in response.json()["models"]}

        sonnet = by_spec["anthropic:claude-sonnet-4-5"]
        assert sonnet["input_price_per_mtok"] == 3.0
        assert sonnet["output_price_per_mtok"] == 15.0

        flash = by_spec["google-gla:gemini-2.5-flash"]
        assert flash["input_price_per_mtok"] == 0.30
        assert flash["output_price_per_mtok"] == 2.50

    async def test_chat_endpoints_require_auth(
        self,
        client: AsyncClient,
        test_settings,
    ):
        """Unauthenticated request to /chat/models returns 401."""
        _chat_enabled_settings(test_settings)

        response = await client.get("/api/v1/chat/models")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# GET /api/v1/users/me/chat-preferences
# ---------------------------------------------------------------------------


class TestGetChatPreferences:
    """GET /api/v1/users/me/chat-preferences"""

    async def test_get_preferences_creates_default_row(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """First GET auto-creates a preferences row with preferred_model=None."""
        _chat_enabled_settings(test_settings)

        response = await client.get(
            "/api/v1/users/me/chat-preferences",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "preferred_model" in data
        assert data["preferred_model"] is None

    async def test_get_preferences_returns_existing_preference(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """If a preference row already exists, GET returns it."""
        _chat_enabled_settings(test_settings)

        from fleetmule_core.models.user_chat_preference import UserChatPreference

        pref = UserChatPreference(
            user_id=test_user.id,
            preferred_model="google-gla:gemini-2.5-flash",
        )
        await pref.save(db)

        response = await client.get(
            "/api/v1/users/me/chat-preferences",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["preferred_model"] == "google-gla:gemini-2.5-flash"


# ---------------------------------------------------------------------------
# PATCH /api/v1/users/me/chat-preferences
# ---------------------------------------------------------------------------


class TestUpdateChatPreferences:
    """PATCH /api/v1/users/me/chat-preferences"""

    async def test_patch_preferences_with_valid_model_persists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """PATCH with a model in CHAT_ALLOWED_MODELS persists and returns it."""
        _chat_enabled_settings(test_settings)

        response = await client.patch(
            "/api/v1/users/me/chat-preferences",
            json={"preferred_model": "google-gla:gemini-2.5-flash"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["preferred_model"] == "google-gla:gemini-2.5-flash"

        # Verify it persists on a second GET
        get_resp = await client.get(
            "/api/v1/users/me/chat-preferences",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert get_resp.json()["preferred_model"] == "google-gla:gemini-2.5-flash"

    async def test_patch_preferences_with_invalid_model_returns_400(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """PATCH with a model NOT in CHAT_ALLOWED_MODELS returns 400."""
        _chat_enabled_settings(test_settings)

        response = await client.patch(
            "/api/v1/users/me/chat-preferences",
            json={"preferred_model": "openai:gpt-999-not-real"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 400
        assert "not allowed" in response.json()["detail"].lower()

    async def test_patch_preferences_requires_auth(
        self,
        client: AsyncClient,
        test_settings,
    ):
        """Unauthenticated PATCH returns 401."""
        _chat_enabled_settings(test_settings)

        response = await client.patch(
            "/api/v1/users/me/chat-preferences",
            json={"preferred_model": "anthropic:claude-sonnet-4-5"},
        )
        assert response.status_code == 401
