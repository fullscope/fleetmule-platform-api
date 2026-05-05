"""
Integration tests for Molly memory CRUD endpoints.

Covers:
  GET    /api/v1/users/me/memories
  POST   /api/v1/users/me/memories
  DELETE /api/v1/users/me/memories/{memory_id}
"""

from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_memory import MemoryCategory
from fleetmule_core.services import memory_service
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import get_password_hash

# ---------------------------------------------------------------------------
# URL constant
# ---------------------------------------------------------------------------

MEMORIES_URL = "/api/v1/users/me/memories"


# ---------------------------------------------------------------------------
# TestListMemories
# ---------------------------------------------------------------------------


class TestListMemories:
    """Tests for GET /api/v1/users/me/memories"""

    async def test_list_memories_empty(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """A user with no memories gets an empty list."""
        response = await client.get(
            MEMORIES_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert data == []

    async def test_list_memories_returns_user_memories(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Memories created for the user are returned by the list endpoint."""
        await memory_service.save_memory(
            db, test_user.id, "Always respond in bullet points", MemoryCategory.workflow
        )
        await memory_service.save_memory(
            db, test_user.id, "I prefer metric units", MemoryCategory.general
        )
        await db.commit()

        response = await client.get(
            MEMORIES_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2

        contents = {item["content"] for item in data}
        assert "Always respond in bullet points" in contents
        assert "I prefer metric units" in contents

        # Each item must have the required fields from UserMemoryRead
        for item in data:
            assert "id" in item
            assert "content" in item
            assert "category" in item
            assert "created_at" in item

    async def test_list_memories_unauthenticated(
        self,
        client: AsyncClient,
    ):
        """Request without a token returns 401."""
        response = await client.get(MEMORIES_URL)
        assert response.status_code == 401

    async def test_list_memories_user_isolation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """User A cannot see User B's memories."""
        # Create a second user
        user_b = User(
            email="user_b_isolation@example.com",
            first_name="B",
            last_name="User",
            hashed_password=get_password_hash("password_b_123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await user_b.save(db)

        # Create memories for user_b only
        await memory_service.save_memory(
            db, user_b.id, "User B private memory", MemoryCategory.general
        )
        await db.commit()

        # test_user (user A) lists their memories — should be empty
        response = await client.get(
            MEMORIES_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert data == []


# ---------------------------------------------------------------------------
# TestCreateMemory
# ---------------------------------------------------------------------------


class TestCreateMemory:
    """Tests for POST /api/v1/users/me/memories"""

    async def test_create_memory_success(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """POST with a valid body returns 201 and the created memory."""
        payload = {"content": "Use short sentences.", "category": "workflow"}

        response = await client.post(
            MEMORIES_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["content"] == "Use short sentences."
        assert data["category"] == "workflow"
        assert "id" in data
        assert "created_at" in data

    async def test_create_memory_default_category(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """POST without a category field defaults to 'general'."""
        payload = {"content": "Always confirm before deleting."}

        response = await client.post(
            MEMORIES_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["content"] == "Always confirm before deleting."
        assert data["category"] == "general"

    async def test_create_memory_workflow_category(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """POST with category='workflow' is accepted and persisted."""
        payload = {"content": "Break large tasks into steps.", "category": "workflow"}

        response = await client.post(
            MEMORIES_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 201
        assert response.json()["category"] == "workflow"

    async def test_create_memory_formatting_category(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """POST with category='formatting' is accepted and persisted."""
        payload = {
            "content": "Use markdown code blocks for all code snippets.",
            "category": "formatting",
        }

        response = await client.post(
            MEMORIES_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 201
        assert response.json()["category"] == "formatting"

    async def test_create_memory_invalid_category(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """POST with an unrecognised category returns 422."""
        payload = {"content": "Some content.", "category": "nonexistent_category"}

        response = await client.post(
            MEMORIES_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 422

    async def test_create_memory_unauthenticated(
        self,
        client: AsyncClient,
    ):
        """POST without a token returns 401."""
        payload = {"content": "Should not be created.", "category": "general"}

        response = await client.post(MEMORIES_URL, json=payload)
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestDeleteMemory
# ---------------------------------------------------------------------------


class TestDeleteMemory:
    """Tests for DELETE /api/v1/users/me/memories/{memory_id}"""

    async def test_delete_memory_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """DELETE on an owned memory returns 204 with no body."""
        memory = await memory_service.save_memory(
            db, test_user.id, "To be deleted.", MemoryCategory.general
        )
        await db.commit()

        response = await client.delete(
            f"{MEMORIES_URL}/{memory.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 204
        # 204 responses must have no body
        assert response.content == b""

    async def test_delete_memory_not_found(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """DELETE on a nonexistent memory ID returns 404."""
        response = await client.delete(
            f"{MEMORIES_URL}/999999",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404

    async def test_delete_memory_other_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """DELETE on another user's memory returns 404 (IDOR protection)."""
        # Create a second user and a memory belonging to them
        other_user = User(
            email="other_user_delete@example.com",
            first_name="Other",
            last_name="User",
            hashed_password=get_password_hash("other_password_123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await other_user.save(db)

        other_memory = await memory_service.save_memory(
            db, other_user.id, "Other user's private memory.", MemoryCategory.general
        )
        await db.commit()

        # test_user tries to delete other_user's memory — must get 404
        response = await client.delete(
            f"{MEMORIES_URL}/{other_memory.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404

    async def test_delete_memory_unauthenticated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
    ):
        """DELETE without a token returns 401."""
        memory = await memory_service.save_memory(
            db, test_user.id, "Auth check memory.", MemoryCategory.general
        )
        await db.commit()

        response = await client.delete(f"{MEMORIES_URL}/{memory.id}")
        assert response.status_code == 401
