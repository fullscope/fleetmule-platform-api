from src.utils.logging import setup_global_logging


def setup_observability():
    setup_global_logging()


__all__ = ["setup_observability"]
