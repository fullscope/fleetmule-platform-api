from fastapi import APIRouter

from src.api.v1.endpoints import auth, clients, drivers, users

api_router = APIRouter()

api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(clients.router, prefix="/clients", tags=["clients"])
api_router.include_router(
    drivers.router,
    prefix="/clients/{client_id}/drivers",
    tags=["drivers"],
)
