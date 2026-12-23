"""Fixtures for simulating legacy on-disk Responses state."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from gateway.platforms.api_server_response_store import ResponseStore


def response_db_path(api):
    return Path(api._response_store_home) / 'response_store.db'


@contextmanager
def response_db(api):
    with closing(sqlite3.connect(response_db_path(api))) as conn, conn:
        yield conn


def reopen_response_store(api, **kwargs):
    api._response_store.close()
    api._response_store = ResponseStore(db_path=str(response_db_path(api)), **kwargs)
    return api._response_store
