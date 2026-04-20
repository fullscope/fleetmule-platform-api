"""
TelegramShareService — downloads documents from S3 and sends them to a
user's Telegram chat via the Bot HTTP API.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import httpx
import structlog
from fleetmule_core.models.document import EntityDocumentFile

logger = structlog.get_logger()

_TELEGRAM_API_BASE = "https://api.telegram.org"


@dataclass
class TelegramShareResult:
    sent_count: int = 0
    failed_count: int = 0
    errors: list[str] = field(default_factory=list)


class TelegramShareService:
    """Sends documents from S3 to a Telegram chat."""

    def __init__(self, bot_token: str) -> None:
        self._bot_token = bot_token
        self._send_url = f"{_TELEGRAM_API_BASE}/bot{bot_token}/sendDocument"

    async def send_document(
        self,
        chat_id: str,
        file_bytes: bytes,
        filename: str,
    ) -> bool:
        """POST a single file to the Telegram sendDocument API.

        Returns True on success, False on any error.
        """
        logger.info(
            "telegram_send_document",
            chat_id=chat_id,
            filename=filename,
            size_bytes=len(file_bytes),
        )
        try:
            async with httpx.AsyncClient(timeout=60.0) as http:
                response = await http.post(
                    self._send_url,
                    data={"chat_id": chat_id},
                    files={"document": (filename, file_bytes)},
                )
            if response.status_code == 200 and response.json().get("ok"):
                logger.info(
                    "telegram_document_sent",
                    chat_id=chat_id,
                    filename=filename,
                )
                return True

            logger.warning(
                "telegram_send_failed",
                chat_id=chat_id,
                filename=filename,
                status_code=response.status_code,
                response_body=response.text[:200],
            )
            return False
        except Exception as exc:
            logger.error(
                "telegram_send_error",
                chat_id=chat_id,
                filename=filename,
                error=str(exc),
            )
            return False

    async def send_message(
        self,
        chat_id: str,
        text: str,
        parse_mode: str = "Markdown",
    ) -> bool:
        """POST a text message to the Telegram sendMessage API.

        Returns True on success, False on any error.
        """
        send_msg_url = f"{_TELEGRAM_API_BASE}/bot{self._bot_token}/sendMessage"
        logger.info(
            "telegram_send_message",
            chat_id=chat_id,
            text_length=len(text),
        )
        try:
            async with httpx.AsyncClient(timeout=30.0) as http:
                payload = {"chat_id": chat_id, "text": text, "parse_mode": parse_mode}
                response = await http.post(send_msg_url, json=payload)

                if response.status_code == 200 and response.json().get("ok"):
                    logger.info("telegram_message_sent", chat_id=chat_id)
                    return True

                # Retry without parse_mode if Telegram can't parse markdown entities
                if (
                    response.status_code == 400
                    and "can't parse entities" in response.text.lower()
                    and parse_mode is not None
                ):
                    logger.warning(
                        "telegram_parse_mode_fallback",
                        chat_id=chat_id,
                        original_parse_mode=parse_mode,
                    )
                    fallback = {"chat_id": chat_id, "text": text}
                    response = await http.post(send_msg_url, json=fallback)
                    if response.status_code == 200 and response.json().get("ok"):
                        logger.info(
                            "telegram_message_sent",
                            chat_id=chat_id,
                            parse_mode="plaintext_fallback",
                        )
                        return True

                logger.warning(
                    "telegram_send_message_failed",
                    chat_id=chat_id,
                    status_code=response.status_code,
                    response_body=response.text[:200],
                )
                return False
        except Exception as exc:
            logger.error(
                "telegram_send_message_error",
                chat_id=chat_id,
                error=str(exc),
            )
            return False

    async def send_media(
        self,
        chat_id: str,
        method: str,
        field_name: str,
        file_name: str,
        file_bytes: bytes,
        mime_type: str,
        caption: str | None = None,
    ) -> dict | None:
        """Send a single media file via sendPhoto/sendAudio/sendVideo/sendDocument.

        Returns the Telegram ``result`` dict on success, None on failure.
        """
        send_url = f"{_TELEGRAM_API_BASE}/bot{self._bot_token}/{method}"
        form_data: dict[str, str] = {"chat_id": chat_id}
        if caption:
            form_data["caption"] = caption
        files_payload = {field_name: (file_name, file_bytes, mime_type)}

        logger.info(
            "telegram_send_media",
            chat_id=chat_id,
            method=method,
            filename=file_name,
            size_bytes=len(file_bytes),
        )
        try:
            async with httpx.AsyncClient(timeout=60.0) as http:
                response = await http.post(
                    send_url, data=form_data, files=files_payload
                )
            if response.status_code == 200 and response.json().get("ok"):
                return response.json()["result"]

            logger.warning(
                "telegram_send_media_failed",
                chat_id=chat_id,
                method=method,
                status_code=response.status_code,
                response_body=response.text[:300],
            )
            return None
        except Exception as exc:
            logger.error(
                "telegram_send_media_error",
                chat_id=chat_id,
                method=method,
                error=str(exc),
            )
            return None

    async def send_media_group(
        self,
        chat_id: str,
        media_items: list[dict],
        multipart_files: dict[str, tuple[str, bytes, str]],
    ) -> list[dict] | None:
        """Send a grouped message via sendMediaGroup.

        Returns the list of Telegram result messages on success, None on failure.
        """
        send_url = f"{_TELEGRAM_API_BASE}/bot{self._bot_token}/sendMediaGroup"
        form_data = {"chat_id": chat_id, "media": json.dumps(media_items)}

        logger.info(
            "telegram_send_media_group",
            chat_id=chat_id,
            file_count=len(multipart_files),
        )
        try:
            async with httpx.AsyncClient(timeout=60.0) as http:
                response = await http.post(
                    send_url, data=form_data, files=multipart_files
                )
            if response.status_code == 200 and response.json().get("ok"):
                return response.json()["result"]

            logger.warning(
                "telegram_send_media_group_failed",
                chat_id=chat_id,
                status_code=response.status_code,
                response_body=response.text[:300],
            )
            return None
        except Exception as exc:
            logger.error(
                "telegram_send_media_group_error",
                chat_id=chat_id,
                error=str(exc),
            )
            return None

    async def send_and_get_message_id(
        self,
        url: str,
        chat_id: str,
        text: str,
        parse_mode: str | None,
        reply_to_message_id: int | str | None = None,
    ) -> int | None:
        """Send a text message via Telegram and return the message_id (or None on failure)."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as http:
                payload: dict = {"chat_id": chat_id, "text": text}
                if parse_mode:
                    payload["parse_mode"] = parse_mode
                if reply_to_message_id:
                    payload["reply_to_message_id"] = reply_to_message_id

                response = await http.post(url, json=payload)

                if response.status_code == 200 and response.json().get("ok"):
                    return response.json()["result"]["message_id"]

                # Retry without parse_mode if Telegram can't parse entities
                if (
                    response.status_code == 400
                    and "can't parse entities" in response.text.lower()
                    and parse_mode
                ):
                    logger.warning(
                        "telegram_parse_mode_fallback",
                        chat_id=chat_id,
                        original_parse_mode=parse_mode,
                    )
                    fallback_payload: dict = {"chat_id": chat_id, "text": text}
                    if reply_to_message_id:
                        fallback_payload["reply_to_message_id"] = reply_to_message_id
                    response = await http.post(url, json=fallback_payload)
                    if response.status_code == 200 and response.json().get("ok"):
                        return response.json()["result"]["message_id"]

                logger.warning(
                    "telegram_send_failed",
                    chat_id=chat_id,
                    status_code=response.status_code,
                    response_body=response.text[:200],
                )
                return None
        except Exception as exc:
            logger.error(
                "telegram_send_error",
                chat_id=chat_id,
                error=str(exc),
            )
            return None

    async def send_all_client_documents(
        self,
        chat_id: str,
        documents: list[EntityDocumentFile],
        s3_service,
    ) -> TelegramShareResult:
        """Download each file from S3 and send it to the Telegram chat.

        Errors per document are logged and accumulated; processing continues.
        """
        result = TelegramShareResult()

        for doc_file in documents:
            filename = doc_file.filename or f"document_{doc_file.id}"
            try:
                file_bytes = await s3_service.download_object(doc_file.s3_key)
                if file_bytes is None:
                    msg = f"S3 download returned no data for '{filename}' (key={doc_file.s3_key})"
                    logger.warning(
                        "telegram_s3_miss", filename=filename, s3_key=doc_file.s3_key
                    )
                    result.failed_count += 1
                    result.errors.append(msg)
                    continue

                success = await self.send_document(
                    chat_id=chat_id,
                    file_bytes=file_bytes,
                    filename=filename,
                )
                if success:
                    result.sent_count += 1
                else:
                    msg = f"Telegram rejected '{filename}'"
                    result.failed_count += 1
                    result.errors.append(msg)

            except Exception as exc:
                msg = f"Unexpected error sending '{filename}': {exc}"
                logger.error(
                    "telegram_send_all_error",
                    filename=filename,
                    error=str(exc),
                )
                result.failed_count += 1
                result.errors.append(msg)

        logger.info(
            "telegram_send_all_complete",
            chat_id=chat_id,
            sent=result.sent_count,
            failed=result.failed_count,
        )
        return result
