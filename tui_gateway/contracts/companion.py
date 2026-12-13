"""The Companion chat (``companion.*``): notes the proactive companion delivered into the persistent
``companion`` session, and the actions the hub offers on them. Handlers: ``tui_gateway/methods_companion.py``;
logic: ``cron/companion_chat.py``."""

from __future__ import annotations

from typing import Literal

from .base import Params, Result
from .common import ProfileParams
from .registry import method


class CompanionNoteState(Result):
    state: Literal["open", "done", "snoozed", "muted"]
    state_text: str
    chat_id: str | None = None
    chat_title: str | None = None


class CompanionThread(Result):
    id: str
    title: str
    sub: str
    muted: bool


class CompanionSettings(Result):
    daily_cap: int
    active_start_hour: int
    active_end_hour: int
    timezone: str
    min_gap_hours: int | None = None
    enabled: bool | None = None
    digest_time: str | None = None
    user_name: str | None = None
    github_user: str | None = None
    covered_topics: list[str] | None = None
    sources: dict[str, bool] | None = None
    forward: bool | None = None
    forward_optout: list[str] | None = None
    writable: list[str] | None = None  # the companion.settings keys this Hermes accepts


class CompanionStateResult(Result):
    notes: dict[str, CompanionNoteState]
    threads: list[CompanionThread]
    interests: list[str]
    quiet: list[str]
    settings: CompanionSettings
    sent_today: int
    watching: int


method("companion.state", params=ProfileParams, result=CompanionStateResult,
       doc="The Companion's notes with their state, its open threads, interests, quiet topics and settings.")


class CompanionActParams(ProfileParams):
    note_id: str
    action: Literal["done", "snooze", "mute", "undo"]
    until: str | None = None  # snooze: tomorrow, friday, next_week or an ISO date


method("companion.act", params=CompanionActParams, result=CompanionNoteState,
       doc="Mark a note done, snooze it, mute its topic or undo that; writes the status of the items it names.")


class CompanionNoteParams(ProfileParams):
    note_id: str


class CompanionChatResult(Result):
    session_id: str
    title: str
    created: bool


method("companion.reply", params=CompanionNoteParams, result=CompanionChatResult,
       doc="The chat forked from a note (made on the first call, the same chat afterwards); starts no turn.")


class CompanionFreshResult(Result):
    session_id: str
    title: str


method("companion.fresh", params=ProfileParams, result=CompanionFreshResult,
       doc="A new chat seeded with the Companion's context; starts no turn.")


class CompanionThreadMute(Params):
    id: str
    muted: bool


class CompanionSettingsParams(ProfileParams):
    daily_cap: int | None = None
    active_start_hour: int | None = None
    active_end_hour: int | None = None
    quiet_add: list[str] | None = None
    quiet_remove: list[str] | None = None
    interest_remove: str | list[str] | None = None
    thread_mute: CompanionThreadMute | None = None
    enabled: bool | None = None  # the switch: false pauses the check, digest and discovery jobs, true resumes them
    digest_time: str | None = None  # HH:MM, inside the active hours
    min_gap_hours: int | None = None
    sources: dict[str, bool] | None = None  # source name -> on; only known names, others keep their value
    user_name: str | None = None
    github_user: str | None = None
    covered_add: list[str] | None = None
    covered_remove: list[str] | None = None
    forward: bool | None = None
    forward_optout_add: list[str] | None = None
    forward_optout_remove: list[str] | None = None


method("companion.settings", params=CompanionSettingsParams, result=CompanionStateResult,
       doc="Change the Companion's settings, quiet topics, interests and muted threads; answers companion.state.")
