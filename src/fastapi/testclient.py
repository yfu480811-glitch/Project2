"""Minimal local shim for FastAPI TestClient."""

from typing import Any

from . import FastAPI


class _Response:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self) -> Any:
        return self._payload


class TestClient:
    __test__ = False

    def __init__(self, app: FastAPI) -> None:
        self.app = app

    def get(self, path: str) -> _Response:
        payload = self.app._dispatch("GET", path)
        return _Response(payload=payload, status_code=200)

    def post(self, path: str, json: dict[str, Any] | None = None) -> _Response:
        payload = self.app._dispatch("POST", path, payload=json)
        return _Response(payload=payload, status_code=200)
