"""RingCentral SMS — outbound send and inbound webhook processing.

Parallel to ``unifiedchat_service.sms`` (Twilio) — ``sms.send.sms_send_service``
and the dispatcher in ``api/v1/endpoints/uc_messages.py`` pick between them
based on the phone-provider field on the inbox.
"""
