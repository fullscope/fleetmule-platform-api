"""Redis-backed debounce buffer for Telegram media groups (albums).

Telegram delivers each photo of an album as a *separate* webhook update sharing
the same ``media_group_id``, with no "album complete" signal.  We buffer each
image in Redis and, ~``DEBOUNCE_SECONDS`` after the last one arrives, drain the
buffer in a single finalize task to produce one grouped ``UcMessage`` whose
``content_attributes.attachments`` array holds every image -- the same shape the
outgoing ``send_media_group`` path produces and the frontend already renders.
"""

from __future__ import annotations

import json
import time

from redis.asyncio import Redis

# Seconds to wait after the last album image before finalizing the group.
DEBOUNCE_SECONDS = 2.5

# Safety-net TTL so a lost finalize task can never leave keys stuck in Redis.
BUFFER_TTL_SECONDS = 300


def _key_base(chat_id: str, media_group_id: str) -> str:
    return f"uc:tg:mg:{chat_id}:{media_group_id}"


# Atomically claim a media group *iff* it has been quiet for >= DEBOUNCE_SECONDS.
# A later-arriving image bumps the ``:ts`` key, so only the finalize firing that
# runs after the truly-last image passes the debounce check; the DEL guarantees
# exactly one firing drains the buffer even if several fire concurrently.
#   KEYS[1]=items list  KEYS[2]=env  KEYS[3]=ts
#   ARGV[1]=now  ARGV[2]=debounce_seconds
_CLAIM_LUA = """
local ts = redis.call('GET', KEYS[3])
if not ts then return nil end
if (tonumber(ARGV[1]) - tonumber(ts)) < tonumber(ARGV[2]) then
  return nil
end
local env = redis.call('GET', KEYS[2])
local items = redis.call('LRANGE', KEYS[1], 0, -1)
redis.call('DEL', KEYS[1], KEYS[2], KEYS[3])
return {env, items}
"""


async def buffer_image(
    redis: Redis,
    chat_id: str,
    media_group_id: str,
    attachment: dict,
    envelope: dict,
    *,
    ttl: int = BUFFER_TTL_SECONDS,
) -> None:
    """Append one album image and (re)set the debounce timestamp.

    ``attachment`` is the per-image dict that will land in
    ``content_attributes.attachments`` (it may carry transient ``_``-prefixed
    keys such as ``_caption`` which are stripped at finalize).  ``envelope`` is
    the representative ``message_data`` (sender/chat/reply context); the first
    image wins via ``SET NX``.
    """
    base = _key_base(chat_id, media_group_id)
    pipe = redis.pipeline()
    pipe.rpush(f"{base}:items", json.dumps(attachment))
    pipe.set(f"{base}:env", json.dumps(envelope), nx=True)
    pipe.set(f"{base}:ts", str(time.time()))
    pipe.expire(f"{base}:items", ttl)
    pipe.expire(f"{base}:env", ttl)
    pipe.expire(f"{base}:ts", ttl)
    await pipe.execute()


async def claim_group(
    redis: Redis,
    chat_id: str,
    media_group_id: str,
    *,
    debounce: float = DEBOUNCE_SECONDS,
) -> tuple[dict, list[dict]] | None:
    """Atomically drain a media group if its debounce window has elapsed.

    Returns ``(envelope, attachments)`` for the firing that wins the claim, or
    ``None`` when the group is still receiving images (debounced) or was already
    drained by another firing.  ``attachments`` is sorted by Telegram message id
    so album order is preserved.
    """
    base = _key_base(chat_id, media_group_id)
    result = await redis.eval(
        _CLAIM_LUA,
        3,
        f"{base}:items",
        f"{base}:env",
        f"{base}:ts",
        str(time.time()),
        str(debounce),
    )
    if not result:
        return None

    env_raw, items_raw = result[0], result[1]
    envelope = json.loads(_to_str(env_raw)) if env_raw else {}
    attachments = [json.loads(_to_str(i)) for i in items_raw]
    attachments.sort(key=lambda a: a.get("telegram_message_id") or 0)
    return envelope, attachments


async def restore_group(
    redis: Redis,
    chat_id: str,
    media_group_id: str,
    envelope: dict,
    attachments: list[dict],
    *,
    ttl: int = BUFFER_TTL_SECONDS,
) -> None:
    """Put a claimed album back, ready to be claimed again at once.

    The claim deletes the buffer, so a finalize that fails after claiming
    leaves its retry nothing to find and the album is lost. Restoring it
    first lets the retry claim it. Items that arrived since the claim are kept
    alongside, and the timestamp is set one debounce window back so the retry
    is not held off by it — unless a newer image has set a later one.
    """
    base = _key_base(chat_id, media_group_id)
    pipe = redis.pipeline()
    for attachment in attachments:
        pipe.rpush(f"{base}:items", json.dumps(attachment))
    pipe.set(f"{base}:env", json.dumps(envelope), nx=True)
    pipe.set(f"{base}:ts", str(time.time() - DEBOUNCE_SECONDS), nx=True)
    pipe.expire(f"{base}:items", ttl)
    pipe.expire(f"{base}:env", ttl)
    pipe.expire(f"{base}:ts", ttl)
    await pipe.execute()


def extract_album_item(message_data: dict) -> dict | None:
    """Build the partial attachment dict for one album sub-message.

    Returns ``None`` when the message carries no supported grouped media.  The
    caller fills in ``telegram_file_path`` (eager ``getFile``) and ``_caption``.
    ``mime_type`` is always set because the frontend picks image-vs-file via
    ``mime_type.startsWith("image/")`` and Telegram photos carry no MIME.
    """
    if photos := message_data.get("photo"):
        largest = photos[-1] if photos else {}
        return {
            "telegram_file_id": largest.get("file_id"),
            "telegram_file_unique_id": largest.get("file_unique_id"),
            "mime_type": "image/jpeg",
            "image_width": largest.get("width"),
            "image_height": largest.get("height"),
            "file_size": largest.get("file_size"),
        }
    if video := message_data.get("video"):
        return {
            "telegram_file_id": video.get("file_id"),
            "telegram_file_unique_id": video.get("file_unique_id"),
            "mime_type": video.get("mime_type") or "video/mp4",
            "file_name": video.get("file_name"),
            "file_size": video.get("file_size"),
            "image_width": video.get("width"),
            "image_height": video.get("height"),
        }
    if doc := message_data.get("document"):
        return {
            "telegram_file_id": doc.get("file_id"),
            "telegram_file_unique_id": doc.get("file_unique_id"),
            "mime_type": doc.get("mime_type") or "application/octet-stream",
            "file_name": doc.get("file_name"),
            "file_size": doc.get("file_size"),
        }
    return None


def _to_str(value) -> str:
    """Redis may return bytes (decode_responses=False) or str."""
    return value.decode() if isinstance(value, bytes) else value
