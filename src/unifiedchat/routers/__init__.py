from fastapi import APIRouter

from .api.attachments import router as attachments_router
from .api.calls import router as calls_router
from .api.contacts import router as contacts_router
from .api.conversations import router as conversations_router
from .api.inboxes import router as inboxes_router
from .api.messages import router as messages_router
from .webhooks.agentmail import router as agentmail_webhook_router
from .webhooks.telegram import router as telegram_webhook_router
from .webhooks.twilio_sms import router as twilio_sms_webhook_router
from .webhooks.twilio_voice import router as twilio_voice_webhook_router
from .ws import router as ws_router


def build_router() -> APIRouter:
    """Build the aggregated unifiedchat router."""
    router = APIRouter()

    # WebSocket route
    router.include_router(ws_router, prefix="/ws", tags=["unifiedchat-ws"])

    # API routes
    router.include_router(
        conversations_router,
        prefix="/api/v1/conversations",
        tags=["unifiedchat-conversations"],
    )
    router.include_router(
        contacts_router,
        prefix="/api/v1/contacts",
        tags=["unifiedchat-contacts"],
    )
    router.include_router(
        inboxes_router,
        prefix="/api/v1/inboxes",
        tags=["unifiedchat-inboxes"],
    )
    router.include_router(
        messages_router,
        prefix="/api/v1/conversations/{conversation_id}/messages",
        tags=["unifiedchat-messages"],
    )
    router.include_router(
        calls_router,
        prefix="/api/v1/contacts/{contact_id}/call",
        tags=["unifiedchat-calls"],
    )
    router.include_router(
        attachments_router,
        prefix="/api/v1/attachments",
        tags=["unifiedchat-attachments"],
    )

    # Webhook routes
    router.include_router(
        telegram_webhook_router,
        prefix="/webhooks/telegram",
        tags=["unifiedchat-webhooks"],
    )
    router.include_router(
        agentmail_webhook_router,
        prefix="/webhooks/agentmail",
        tags=["unifiedchat-webhooks"],
    )
    router.include_router(
        twilio_sms_webhook_router,
        prefix="/webhooks/twilio/sms",
        tags=["unifiedchat-webhooks"],
    )
    router.include_router(
        twilio_voice_webhook_router,
        prefix="/webhooks/twilio/voice",
        tags=["unifiedchat-webhooks"],
    )

    return router
