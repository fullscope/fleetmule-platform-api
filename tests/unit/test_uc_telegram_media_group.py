"""Unit tests for Telegram media-group (album) grouping.

Covers the Redis debounce buffer (``media_group.py``), the buffering/scheduling
path, the finalize orchestration, and the prepared-content path on
``TelegramIncomingMessageService.process``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_message import ChannelType, ContentType, UcMessage

from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.telegram import media_group
from src.services.unifiedchat_service.telegram.incoming import (
    PreparedMessage,
    TelegramIncomingMessageService,
)
from src.services.unifiedchat_service.telegram.media_group import (
    buffer_image,
    claim_group,
    extract_album_item,
)
from src.workers.tasks import uc_telegram


class FakePipeline:
    def __init__(self, redis: FakeRedis):
        self._redis = redis
        self._ops: list = []

    def rpush(self, key, value):
        self._ops.append(("rpush", key, value))
        return self

    def set(self, key, value, nx: bool = False):
        self._ops.append(("set", key, value, nx))
        return self

    def expire(self, key, ttl):
        self._ops.append(("expire", key, ttl))
        return self

    async def execute(self):
        for op in self._ops:
            if op[0] == "rpush":
                await self._redis.rpush(op[1], op[2])
            elif op[0] == "set":
                await self._redis.set(op[1], op[2], nx=op[3])
            elif op[0] == "expire":
                await self._redis.expire(op[1], op[2])
        self._ops = []


class FakeRedis:
    """Minimal in-memory async Redis emulating the ops used by media_group.

    ``eval`` reproduces the claim Lua: drain iff quiet for >= debounce seconds.
    """

    def __init__(self):
        self.store: dict = {}

    def pipeline(self):
        return FakePipeline(self)

    async def rpush(self, key, value):
        self.store.setdefault(key, []).append(value)

    async def set(self, key, value, nx: bool = False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def expire(self, key, ttl):
        return True

    async def eval(self, script, numkeys, *args):
        keys = args[:numkeys]
        argv = args[numkeys:]
        items_key, env_key, ts_key = keys
        now, debounce = float(argv[0]), float(argv[1])
        ts = self.store.get(ts_key)
        if ts is None:
            return None
        if now - float(ts) < debounce:
            return None
        env = self.store.get(env_key)
        items = list(self.store.get(items_key, []))
        for k in (items_key, env_key, ts_key):
            self.store.pop(k, None)
        return [env, items]

    async def aclose(self):
        pass


def _photo_msg(message_id: int, file_id: str, caption: str | None = None) -> dict:
    msg = {
        "message_id": message_id,
        "media_group_id": "MG1",
        "from": {"id": 12345, "first_name": "Ann"},
        "chat": {"id": 12345, "type": "private"},
        "photo": [
            {"file_id": f"{file_id}_s", "file_unique_id": f"{file_id}_su", "width": 90},
            {
                "file_id": file_id,
                "file_unique_id": f"{file_id}_u",
                "width": 1280,
                "height": 720,
                "file_size": 5000,
            },
        ],
    }
    if caption is not None:
        msg["caption"] = caption
    return msg


class TestExtractAlbumItem:
    def test_photo_sets_image_mime_and_largest_file_id(self):
        item = extract_album_item(_photo_msg(1, "PHOTO1"))
        assert item is not None
        assert item["telegram_file_id"] == "PHOTO1"
        assert item["mime_type"] == "image/jpeg"
        assert item["image_width"] == 1280
        assert item["file_size"] == 5000

    def test_document_uses_real_mime(self):
        item = extract_album_item(
            {
                "document": {
                    "file_id": "D1",
                    "mime_type": "application/pdf",
                    "file_name": "x.pdf",
                }
            }
        )
        assert item["mime_type"] == "application/pdf"
        assert item["file_name"] == "x.pdf"

    def test_no_media_returns_none(self):
        assert extract_album_item({"text": "hi"}) is None


class TestBufferAndClaim:
    async def test_claim_returns_all_images_sorted_after_debounce(self):
        redis = FakeRedis()
        env = {"chat": {"id": 1, "type": "private"}}
        # Buffer out of order (message_id 2 before 1) to verify sorting.
        await buffer_image(
            redis, "1", "MG1", {"telegram_file_id": "B", "telegram_message_id": 2}, env
        )
        await buffer_image(
            redis, "1", "MG1", {"telegram_file_id": "A", "telegram_message_id": 1}, env
        )

        result = await claim_group(redis, "1", "MG1", debounce=0.0)
        assert result is not None
        envelope, attachments = result
        assert envelope == env
        assert [a["telegram_file_id"] for a in attachments] == ["A", "B"]

    async def test_claim_during_debounce_returns_none(self):
        redis = FakeRedis()
        await buffer_image(
            redis, "1", "MG1", {"telegram_file_id": "A", "telegram_message_id": 1}, {}
        )
        # Default 2.5s window: the image just arrived -> still debounced.
        assert await claim_group(redis, "1", "MG1") is None

    async def test_second_claim_after_drain_returns_none(self):
        redis = FakeRedis()
        await buffer_image(
            redis, "1", "MG1", {"telegram_file_id": "A", "telegram_message_id": 1}, {}
        )
        assert await claim_group(redis, "1", "MG1", debounce=0.0) is not None
        # Buffer drained -> a concurrent/late firing gets nothing.
        assert await claim_group(redis, "1", "MG1", debounce=0.0) is None

    async def test_claim_unknown_group_returns_none(self):
        redis = FakeRedis()
        assert await claim_group(redis, "1", "NOPE", debounce=0.0) is None


class TestBufferMediaGroupImage:
    async def test_buffers_and_schedules_finalize(self):
        redis = FakeRedis()
        with (
            patch.object(
                TelegramIncomingMessageService,
                "_resolve_telegram_file_path",
                new_callable=AsyncMock,
                return_value="photos/file_1.jpg",
            ),
            patch.object(
                uc_telegram.finalize_telegram_media_group, "apply_async"
            ) as apply_async,
        ):
            await uc_telegram._buffer_media_group_image(
                redis, "12345", _photo_msg(1, "PHOTO1", caption="album!")
            )

        # Item buffered with resolved path, message id, and transient caption.
        items = redis.store["uc:tg:mg:12345:MG1:items"]
        assert len(items) == 1
        # Finalize scheduled with the debounce countdown.
        apply_async.assert_called_once()
        assert apply_async.call_args.kwargs["countdown"] == media_group.DEBOUNCE_SECONDS
        assert apply_async.call_args.kwargs["args"] == ["12345", "MG1"]

    async def test_non_media_message_is_skipped(self):
        redis = FakeRedis()
        with patch.object(
            uc_telegram.finalize_telegram_media_group, "apply_async"
        ) as apply_async:
            await uc_telegram._buffer_media_group_image(
                redis, "12345", {"media_group_id": "MG1", "text": "no media"}
            )
        apply_async.assert_not_called()
        assert redis.store == {}


class TestFinalizeMediaGroup:
    async def test_creates_single_grouped_image_message(self):
        redis = FakeRedis()
        envelope = _photo_msg(1, "PHOTO1", caption="my album")
        attachments = [
            {
                "telegram_file_id": "A",
                "mime_type": "image/jpeg",
                "telegram_message_id": 1,
                "_caption": "my album",
            },
            {
                "telegram_file_id": "B",
                "mime_type": "image/jpeg",
                "telegram_message_id": 2,
                "_caption": None,
            },
        ]

        db = AsyncMock()

        @asynccontextmanager
        async def fake_db_factory():
            yield (db, MagicMock())

        process_mock = AsyncMock()

        with (
            patch("redis.asyncio.Redis.from_url", return_value=redis),
            patch.object(
                media_group,
                "claim_group",
                new_callable=AsyncMock,
                return_value=(envelope, attachments),
            ),
            patch.object(uc_telegram, "get_async_db_with_factory", fake_db_factory),
            patch.object(
                uc_telegram,
                "_resolve_inbox",
                new_callable=AsyncMock,
                return_value=MagicMock(id=10),
            ),
            patch("src.events.listeners.register_listeners"),
            patch.object(TelegramIncomingMessageService, "process", process_mock),
        ):
            await uc_telegram._finalize_telegram_media_group_async("12345", "MG1")

        process_mock.assert_awaited_once()
        prepared: PreparedMessage = process_mock.await_args.kwargs["prepared"]
        assert prepared.content == "my album"
        assert prepared.content_type == ContentType.image
        assert len(prepared.content_attributes["attachments"]) == 2
        assert prepared.content_attributes["media_group_id"] == "MG1"
        # Transient caption key stripped from attachments.
        assert all(
            "_caption" not in a for a in prepared.content_attributes["attachments"]
        )

    async def test_an_album_whose_finalize_fails_is_claimed_again_by_the_retry(self):
        # The claim deletes the buffer. A finalize that failed after claiming
        # used to leave its retry nothing to claim, and the album was lost.
        redis = FakeRedis()
        envelope = _photo_msg(1, "PHOTO1", caption="damage")
        for n, file_id in ((1, "A"), (2, "B")):
            await buffer_image(
                redis,
                "12345",
                "MG1",
                {
                    "telegram_file_id": file_id,
                    "mime_type": "image/jpeg",
                    "telegram_message_id": n,
                    "_caption": "damage" if n == 1 else None,
                },
                envelope,
            )
        redis.store["uc:tg:mg:12345:MG1:ts"] = "0"  # debounce window long passed

        @asynccontextmanager
        async def fake_db_factory():
            yield (AsyncMock(), MagicMock())

        process_mock = AsyncMock(side_effect=[RuntimeError("db went away"), None])
        with (
            patch("redis.asyncio.Redis.from_url", return_value=redis),
            patch.object(uc_telegram, "get_async_db_with_factory", fake_db_factory),
            patch.object(
                uc_telegram,
                "_resolve_inbox",
                new_callable=AsyncMock,
                return_value=MagicMock(id=10),
            ),
            patch("src.events.listeners.register_listeners"),
            patch.object(TelegramIncomingMessageService, "process", process_mock),
        ):
            try:
                await uc_telegram._finalize_telegram_media_group_async("12345", "MG1")
            except RuntimeError:
                pass
            else:
                raise AssertionError("the failure must reach Celery to be retried")
            await uc_telegram._finalize_telegram_media_group_async("12345", "MG1")

        assert process_mock.await_count == 2
        retried: PreparedMessage = process_mock.await_args.kwargs["prepared"]
        assert [
            a["telegram_file_id"] for a in retried.content_attributes["attachments"]
        ] == ["A", "B"]
        assert retried.content == "damage"

    async def test_no_claim_is_noop(self):
        redis = FakeRedis()
        process_mock = AsyncMock()
        with (
            patch("redis.asyncio.Redis.from_url", return_value=redis),
            patch.object(
                media_group, "claim_group", new_callable=AsyncMock, return_value=None
            ),
            patch.object(TelegramIncomingMessageService, "process", process_mock),
        ):
            await uc_telegram._finalize_telegram_media_group_async("12345", "MG1")
        process_mock.assert_not_called()


class TestPreparedProcessPath:
    """The prepared path reuses contact/conversation/event logic but injects
    the grouped attachments instead of running _extract_content."""

    async def test_prepared_creates_image_message_with_attachments(self):
        dispatcher = AsyncMock(spec=UcEventDispatcher)
        dispatcher.dispatch = AsyncMock()
        # No earlier copy of the album message is stored.
        db = AsyncMock()
        db.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=None)))
        svc = TelegramIncomingMessageService(
            db=db,
            chat_id="12345",
            chat_type="private",
            chat_title=None,
            inbox=MagicMock(id=10, lock_to_single_conversation=False),
            dispatcher=dispatcher,
        )

        contact = MagicMock(id=100)
        conv = MagicMock(spec=UcConversation)
        conv.id = 1
        conv.carrier_id = 5
        conv.status = ConversationStatus.pending
        conv.additional_attributes = {}
        conv.save = AsyncMock()
        msg = MagicMock(spec=UcMessage, id=1)
        create_mock = AsyncMock(return_value=msg)
        extract_mock = AsyncMock()

        attachments = [
            {"telegram_file_id": "A", "mime_type": "image/jpeg"},
            {"telegram_file_id": "B", "mime_type": "image/jpeg"},
        ]
        prepared = PreparedMessage(
            content="caption",
            content_type=ContentType.image,
            content_attributes={"attachments": attachments, "media_group_id": "MG1"},
        )

        with (
            patch.object(
                ContactInboxBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(contact, MagicMock()),
            ),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
            patch.object(svc, "_extract_content", extract_mock),
        ):
            await svc.process(
                _photo_msg(1, "PHOTO1", caption="caption"), prepared=prepared
            )

        # _extract_content is bypassed entirely on the prepared path.
        extract_mock.assert_not_called()
        kwargs = create_mock.call_args[1]
        assert kwargs["content_type"] == ContentType.image
        assert kwargs["channel_type"] == ChannelType.telegram
        assert kwargs["content_attributes"]["attachments"] == attachments
        assert kwargs["content_attributes"]["media_group_id"] == "MG1"
