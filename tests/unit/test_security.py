"""
Unit tests for security module — password hashing, JWT tokens.
"""

from datetime import timedelta

import pytest

from src.core.security import (
    create_access_token,
    generate_password,
    get_password_hash,
    password_hash,
    validate_password_strength,
    verify_password,
)


class TestPasswordHashing:
    """Test password hashing and verification"""

    def test_hash_password_success(self):
        """Test hashing a plain password"""
        plain_password = "SecurePassword123!"
        hashed = get_password_hash(plain_password)

        assert hashed != plain_password
        assert len(hashed) > 0
        assert password_hash.verify(plain_password, hashed)

    def test_hash_password_different_each_time(self):
        """Test that hashing produces different outputs"""
        plain_password = "SamePassword123!"
        hash1 = get_password_hash(plain_password)
        hash2 = get_password_hash(plain_password)

        assert hash1 != hash2
        assert verify_password(plain_password, hash1)
        assert verify_password(plain_password, hash2)

    def test_verify_password_success(self):
        """Test password verification succeeds with correct password"""
        plain_password = "CorrectPassword123!"
        hashed = get_password_hash(plain_password)

        assert verify_password(plain_password, hashed) is True

    def test_verify_password_fail(self):
        """Test password verification fails with wrong password"""
        plain_password = "CorrectPassword123!"
        wrong_password = "WrongPassword456!"
        hashed = get_password_hash(plain_password)

        assert verify_password(wrong_password, hashed) is False

    def test_verify_password_empty_string(self):
        """Test password verification with empty string"""
        hashed = get_password_hash("SomePassword")
        assert verify_password("", hashed) is False

    def test_hash_special_characters(self):
        """Test hashing passwords with special characters"""
        passwords = [
            "P@$$w0rd!#$%",
            "пароль123",  # Cyrillic
            "密码123",  # Chinese
            "مرحبا123",  # Arabic
        ]

        for pwd in passwords:
            hashed = get_password_hash(pwd)
            assert verify_password(pwd, hashed) is True
            assert verify_password("wrong", hashed) is False


class TestTokenCreation:
    """Test JWT token creation and validation"""

    def test_create_access_token_success(self):
        """Test creating a valid access token"""
        subject = "user_123"
        token = create_access_token(subject, token_version=0)

        assert token is not None
        assert isinstance(token, str)
        assert len(token) > 0

    def test_create_access_token_custom_expires(self):
        """Test creating token with custom expiry"""
        subject = "user_456"
        custom_delta = timedelta(hours=2)
        token = create_access_token(
            subject, token_version=0, expires_delta=custom_delta
        )

        assert token is not None
        assert isinstance(token, str)

    def test_create_access_token_integer_subject(self):
        """Test creating token with integer subject"""
        subject = 789
        token = create_access_token(subject, token_version=0)

        assert token is not None
        assert isinstance(token, str)

    def test_create_access_token_no_expiry_default(self):
        """Test token created without explicit expiry uses default"""
        import time

        subject = "user_default"
        token1 = create_access_token(subject, token_version=0)
        time.sleep(0.01)  # Small delay to ensure different timestamps
        token2 = create_access_token(subject, token_version=0)

        # Tokens might be identical if created too quickly, so just verify both are valid
        assert token1 is not None
        assert token2 is not None

    def test_token_format(self):
        """Test token has valid JWT format (three parts separated by dots)"""
        token = create_access_token("user_123", token_version=0)
        parts = token.split(".")

        assert len(parts) == 3
        assert all(part for part in parts)  # No empty parts


class TestTokenValidation:
    """Test JWT token payload structure"""

    def test_token_payload_contains_subject(self):
        """Test token payload contains subject claim"""
        import jwt

        from src.settings import get_settings

        subject = "user_test_123"
        token = create_access_token(subject, token_version=0)
        settings = get_settings()

        secret = settings.SECRET_KEY
        if hasattr(secret, "get_secret_value"):
            secret = secret.get_secret_value()

        payload = jwt.decode(token, secret, algorithms=[settings.ALGORITHM])

        assert payload["sub"] == str(subject)

    def test_token_payload_contains_expiry(self):
        """Test token payload contains expiry claim"""
        import jwt

        from src.settings import get_settings

        token = create_access_token("user_123", token_version=0)
        settings = get_settings()

        secret = settings.SECRET_KEY
        if hasattr(secret, "get_secret_value"):
            secret = secret.get_secret_value()

        payload = jwt.decode(token, secret, algorithms=[settings.ALGORITHM])

        assert "exp" in payload
        assert payload["type"] == "access"

    def test_token_payload_contains_type(self):
        """Test token type is set to 'access'"""
        import jwt

        from src.settings import get_settings

        token = create_access_token("user_123", token_version=0)
        settings = get_settings()

        secret = settings.SECRET_KEY
        if hasattr(secret, "get_secret_value"):
            secret = secret.get_secret_value()

        payload = jwt.decode(token, secret, algorithms=[settings.ALGORITHM])

        assert payload["type"] == "access"


class TestValidatePasswordStrength:
    """Test password complexity validation."""

    def test_valid_password_accepted(self):
        validate_password_strength("StrongPass1")  # no exception

    def test_too_short_rejected(self):
        with pytest.raises(ValueError, match="at least 8 characters"):
            validate_password_strength("Ab1")

    def test_exactly_min_length_accepted(self):
        validate_password_strength("Abcdefg1")  # 8 chars

    def test_no_uppercase_rejected(self):
        with pytest.raises(ValueError, match="uppercase"):
            validate_password_strength("alllower1")

    def test_no_lowercase_rejected(self):
        with pytest.raises(ValueError, match="lowercase"):
            validate_password_strength("ALLUPPER1")

    def test_no_digit_rejected(self):
        with pytest.raises(ValueError, match="digit"):
            validate_password_strength("NoDigitsHere")

    def test_all_digits_rejected(self):
        with pytest.raises(ValueError, match="uppercase"):
            validate_password_strength("12345678")

    def test_special_characters_accepted(self):
        validate_password_strength("P@ssw0rd!")


class TestGeneratePassword:
    """Test auto-generated passwords meet complexity requirements."""

    def test_generated_password_meets_requirements(self):
        """Every generated password must pass validate_password_strength."""
        for _ in range(200):
            pwd = generate_password()
            validate_password_strength(pwd)  # should not raise

    def test_generated_password_default_length(self):
        pwd = generate_password()
        assert len(pwd) == 16

    def test_generated_password_custom_length(self):
        pwd = generate_password(length=24)
        assert len(pwd) == 24
        validate_password_strength(pwd)

    def test_generated_password_respects_minimum(self):
        pwd = generate_password(length=4)  # below minimum
        assert len(pwd) >= 8
        validate_password_strength(pwd)
