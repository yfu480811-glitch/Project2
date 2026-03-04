"""Minimal local shim for FastAPI used in offline sandbox tests."""

from collections.abc import Callable
from typing import Any


class FastAPI:
    def __init__(self, title: str = "app", debug: bool = False) -> None:
        self.title = title
        self.debug = debug
        self._routes: dict[tuple[str, str], Callable[..., Any]] = {}

    def get(self, path: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self._routes[("GET", path)] = func
            return func

        return decorator

    def post(self, path: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self._routes[("POST", path)] = func
            return func

        return decorator

    def _dispatch(self, method: str, path: str, payload: Any | None = None) -> Any:
        handler = self._routes[(method, path)]
        if payload is None:
            return handler()
        return handler(payload)
