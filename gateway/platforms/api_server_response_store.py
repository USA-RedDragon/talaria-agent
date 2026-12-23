"""Schedule Responses API persistence without blocking the event loop."""

import asyncio
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from persistence_assembly import open_api_response_repository
from persistence.gateway.api_responses import MAX_STORED_RESPONSES, ResponseRepositoryFactory

_P = ParamSpec('_P')
_T = TypeVar('_T')


class ResponseStore:
    def __init__(self, max_size: int = MAX_STORED_RESPONSES, db_path: str | None = None,
                 max_identities: int | None = None, *,
                 repository_factory: ResponseRepositoryFactory = open_api_response_repository):
        self._repository = repository_factory(db_path=db_path, max_size=max_size, max_identities=max_identities)

    def atomically(self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        """Run a sequence of store calls without interleaving another caller's operations."""
        with self._repository.serialized():
            return fn(*args, **kwargs)

    async def off_loop(self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        return await asyncio.to_thread(self.atomically, fn, *args, **kwargs)

    def get(self, response_id: str) -> dict[str, Any] | None:
        return self._repository.get(response_id)

    def put(self, response_id: str, data: dict[str, Any]) -> None:
        self._repository.put(response_id, data)

    def delete(self, response_id: str) -> bool:
        return self._repository.delete(response_id)

    def get_conversation(self, name: str) -> str | None:
        return self._repository.get_conversation(name)

    def set_conversation(self, name: str, response_id: str) -> None:
        self._repository.set_conversation(name, response_id)

    def bind_request_key(self, key: str, fingerprint: str, *, model: Any = None) -> bool:
        return self._repository.bind_request_key(key, fingerprint, model=model)

    def request_model(self, key: str, fallback: Any) -> Any:
        return self._repository.request_model(key, fallback)

    def output_index(self, key: str, item_id: str) -> int:
        return self._repository.output_index(key, item_id)

    def order_output(self, key: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._repository.order_output(key, items)

    def request_created_at(self, key: str) -> int | None:
        return self._repository.request_created_at(key)

    def request_key_matches(self, key: str, fingerprint: str) -> bool:
        return self._repository.request_key_matches(key, fingerprint)

    def request_admission(self, key: str) -> str | None:
        return self._repository.request_admission(key)

    def bind_request_admission(self, key: str, admission_id: str) -> None:
        self._repository.bind_request_admission(key, admission_id)

    def forget_unadmitted_request(self, key: str) -> None:
        self._repository.forget_unadmitted_request(key)

    def close(self) -> None:
        self._repository.close()

    def __len__(self) -> int:
        return len(self._repository)
