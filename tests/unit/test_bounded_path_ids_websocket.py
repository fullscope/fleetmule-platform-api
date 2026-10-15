"""``bounded_path_ids`` is an app-level dependency, so it runs for WebSocket
routes too. FastAPI passes no ``Request`` to a WebSocket route's dependencies,
so the dependency must take an ``HTTPConnection``: with ``Request`` every
WebSocket handshake failed with a TypeError (500).
"""

from fastapi import Depends, FastAPI, WebSocket
from fastapi.testclient import TestClient

from src.api.errors import MAX_RECORD_ID, bounded_path_ids


def _app() -> FastAPI:
    app = FastAPI(dependencies=[Depends(bounded_path_ids)])

    @app.get("/things/{thing_id}")
    async def read_thing(thing_id: int) -> dict:
        return {"id": thing_id}

    @app.websocket("/ws/{thing_id}")
    async def ws_thing(websocket: WebSocket, thing_id: int) -> None:
        await websocket.accept()
        await websocket.send_json({"id": thing_id})
        await websocket.close()

    return app


def test_websocket_route_connects():
    with TestClient(_app()).websocket_connect("/ws/7") as ws:
        assert ws.receive_json() == {"id": 7}


def test_http_route_still_bounds_ids():
    client = TestClient(_app())
    assert client.get("/things/7").status_code == 200
    assert client.get(f"/things/{MAX_RECORD_ID + 1}").status_code == 422
