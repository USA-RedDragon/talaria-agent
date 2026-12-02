"""Input the CLI queues for itself: a goal continuation, a /loop tick, a heartbeat, a note about the browser.

The queue holds plain strings, and a plain string is staged as the user's own message. Text Hermes wrote is queued
as an ``InjectedInput`` so its row says so (``display_metadata.authorship``) and no client shows it as the user's.
"""

from __future__ import annotations

from agent.authorship import injected


class InjectedInput(str):
    """Text Hermes put on the CLI's input queue; ``kind`` is its ``agent.authorship`` kind."""

    __slots__ = ("kind",)

    def __new__(cls, text: str, kind: str):
        obj = super().__new__(cls, text)
        obj.kind = kind
        return obj

    def __getnewargs__(self):  # copy/pickle rebuild via __new__
        return (str(self), self.kind)

    @property
    def authorship(self) -> dict:
        return injected(self.kind)
