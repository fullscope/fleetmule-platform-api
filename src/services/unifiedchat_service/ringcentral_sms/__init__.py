"""RingCentral SMS — outbound send and inbound webhook processing.

Parallel to ``unifiedchat_service.sms`` (Twilio) — the dispatcher in
``api/v1/endpoints/uc_messages.py`` picks between them based on the
phone-provider field on the inbox.
"""
