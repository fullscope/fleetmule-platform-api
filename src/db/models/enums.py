import enum


class CIEnum(str, enum.Enum):
    """Case-insensitive string enum — accepts 'LOW', 'Low', 'low', etc."""

    @classmethod
    def _missing_(cls, value: object):
        if isinstance(value, str):
            lower = value.lower()
            for member in cls:
                if member.value == lower:
                    return member
        return None
