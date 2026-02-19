from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.core.observability import setup_observability
from src.db import init_db

setup_observability()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(lifespan=lifespan)
