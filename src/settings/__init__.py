from .settings import Settings, get_settings

__all__ = ["Settings", "get_settings", "settings"]


class _LazySettings:
    """Proxy that forwards every attribute access to ``get_settings()``.

    This object is bound as ``src.settings.settings`` (shadowing the
    submodule of the same name) so that callers which do::

        from src.settings import settings
        settings.SOME_FIELD

    continue to work without triggering an eager ``get_settings()`` call at
    import time.  Deferring the call means tests can clear the lru_cache and
    monkeypatch settings *before* the singleton is first created (P0-5 fix).
    """

    def __getattr__(self, name: str):  # noqa: ANN001, ANN201
        return getattr(get_settings(), name)

    def __repr__(self) -> str:  # pragma: no cover
        return repr(get_settings())


# Shadow the ``settings`` submodule with the lazy proxy so that
# ``from src.settings import settings`` yields this proxy, not the module.
settings = _LazySettings()
