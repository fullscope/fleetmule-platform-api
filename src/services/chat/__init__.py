"""Web chat service — AI assistant for the fleetmule-web interface."""

from .chat_service import ChatService
from .events import ChatEvent
from .models_registry import REGISTRY, ModelInfo, get_model_info

__all__ = ["ChatService", "ChatEvent", "ModelInfo", "REGISTRY", "get_model_info"]
