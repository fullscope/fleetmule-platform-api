def register_tasks(celery_app):
    """Register all unifiedchat Celery tasks with the host's Celery app."""
    from .email_tasks import process_inbound_email
    from .telegram_tasks import process_telegram_event
    from .twilio_tasks import process_twilio_sms
    from .voice_tasks import process_voice_call, process_voice_status_update

    celery_app.task(name="unifiedchat.process_telegram_event")(process_telegram_event)
    celery_app.task(name="unifiedchat.process_inbound_email")(process_inbound_email)
    celery_app.task(name="unifiedchat.process_twilio_sms")(process_twilio_sms)
    celery_app.task(name="unifiedchat.process_voice_call")(process_voice_call)
    celery_app.task(name="unifiedchat.process_voice_status")(
        process_voice_status_update
    )
