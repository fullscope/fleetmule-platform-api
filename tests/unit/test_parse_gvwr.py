"""Unit tests for the _parse_gvwr helper in permit_automation."""


def test_parse_gvwr():
    from src.workers.tasks.permit_automation import _parse_gvwr

    assert _parse_gvwr("80000") == 80000
    assert _parse_gvwr("80,000") == 80000
    assert _parse_gvwr(" 80000 ") == 80000
    assert _parse_gvwr(None) is None
    assert _parse_gvwr("") is None
    assert _parse_gvwr("abc") is None
