"""Encryption service for sensitive data (SSN) using Fernet."""

from cryptography.fernet import Fernet, InvalidToken

from src.settings import get_settings


class EncryptionError(Exception):
    """Custom exception for encryption errors."""

    pass


class EncryptionService:
    """Service for encrypting and decrypting sensitive data using Fernet."""

    def __init__(self, encryption_key: str) -> None:
        """
        Initialize the encryption service.

        Args:
            encryption_key: Base64-encoded Fernet key.

        Raises:
            EncryptionError: If the encryption key is invalid.
        """
        if not encryption_key:
            raise EncryptionError("Encryption key is required but not provided")

        try:
            self._fernet = Fernet(encryption_key.encode())
        except Exception as e:
            raise EncryptionError(f"Invalid encryption key: {e}") from e

    def encrypt(self, plaintext: str) -> str:
        """
        Encrypt plaintext string.

        Args:
            plaintext: The string to encrypt.

        Returns:
            Base64-encoded encrypted string.

        Raises:
            EncryptionError: If encryption fails.
        """
        if not plaintext:
            return ""

        try:
            encrypted_bytes = self._fernet.encrypt(plaintext.encode("utf-8"))
            return encrypted_bytes.decode("utf-8")
        except Exception as e:
            raise EncryptionError(f"Encryption failed: {e}") from e

    def decrypt(self, ciphertext: str) -> str:
        """
        Decrypt ciphertext string.

        Args:
            ciphertext: Base64-encoded encrypted string.

        Returns:
            Decrypted plaintext string.

        Raises:
            EncryptionError: If decryption fails (invalid key or corrupted data).
        """
        if not ciphertext:
            return ""

        try:
            decrypted_bytes = self._fernet.decrypt(ciphertext.encode("utf-8"))
            return decrypted_bytes.decode("utf-8")
        except InvalidToken as e:
            raise EncryptionError(
                "Decryption failed: Invalid token (wrong key or corrupted data)"
            ) from e
        except Exception as e:
            raise EncryptionError(f"Decryption failed: {e}") from e


_encryption_service: EncryptionService | None = None


def get_encryption_service() -> EncryptionService:
    """
    Get the singleton encryption service instance.

    Returns:
        EncryptionService instance.

    Raises:
        EncryptionError: If the encryption key is not configured.
    """
    global _encryption_service

    if _encryption_service is None:
        settings = get_settings()
        _encryption_service = EncryptionService(settings.ENCRYPTION_KEY)

    return _encryption_service


def generate_encryption_key() -> str:
    """
    Generate a new Fernet encryption key.

    Returns:
        Base64-encoded Fernet key as a string.
    """
    return Fernet.generate_key().decode("utf-8")
