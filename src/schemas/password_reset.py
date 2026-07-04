from pydantic import EmailStr
from sqlmodel import SQLModel


class ForgotPasswordRequest(SQLModel):
    email: EmailStr


class ForgotPasswordResponse(SQLModel):
    detail: str


class ResetPasswordRequest(SQLModel):
    token: str
    new_password: str


class ResetPasswordResponse(SQLModel):
    detail: str
