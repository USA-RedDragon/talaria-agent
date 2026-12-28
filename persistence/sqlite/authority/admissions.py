"""``AdmissionRepository`` on SQLite: the bound profile's admission ledger in ``session_admissions`` and its
``state_meta`` keys. Each verb converts its typed parameters to the transaction function's arguments, runs it under
:func:`refused` and converts the row to the contract record.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import fields
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Sequence

from persistence.authority.admissions import (
    ANY_HEAD,
    AdmissionRecord,
    AdmissionResult,
    AnyHead,
    ApiTargetClaim,
    CapturedResult,
    AdmissionGate,
    ClaimedAdmission,
    PublicationCheck,
    QueuedFold,
    QueuedReplacement,
    TranscriptRewrite,
    TurnBoundary,
    UnheldMedia,
)
from persistence.core.errors import PermanentStoreError

from .._backend import SQLiteStore, register_repository
from .._state.trash import not_trashed_sql
from . import _admission_media as media
from . import _admission_owner as owner
from . import _admission_store as store
from ._runtime import refused, retry_terminal_admission

if TYPE_CHECKING:
    from persistence.authority.bindings import SessionBinding
    from persistence.gateway.hosted_rooms import HostedMemberGuard

__all__ = ["SQLiteAdmissionRepository"]

_RECORD_FIELDS = tuple(f.name for f in fields(AdmissionRecord))


def _record(row: Mapping[str, Any] | None) -> AdmissionRecord | None:
    if row is None:
        return None
    return AdmissionRecord(**{name: row[name] for name in _RECORD_FIELDS})


def _claimed(row: Mapping[str, Any]) -> ClaimedAdmission:
    return ClaimedAdmission(**{name: row[name] for name in _RECORD_FIELDS}, transcript_mark=row["transcript_mark"],
                            queued_owner_epoch=row["queued_owner_epoch"], resume=row.get("resume"))


class SQLiteAdmissionRepository:
    """The admission ledger of the bound profile's ``state.db``."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    # Writes

    def admit(self, *, epoch: int, principal_id: str, session_id: str, request_id: str, payload: Mapping[str, Any],
              intent: Literal["queue", "steer", "redirect"] = "queue", gate: AdmissionGate = None,
              replaces: QueuedReplacement | None = None, supersedes: str | None = None,
              api_target: ApiTargetClaim | None = None, rewrite: TranscriptRewrite | None = None,
              hosted: HostedMemberGuard | None = None, fold: QueuedFold | None = None) -> tuple[AdmissionRecord, bool]:
        with refused():
            row, created = store.admit_session_input(
                self._store.holder(), epoch=epoch, principal_id=principal_id, session_id=session_id,
                request_id=request_id, payload=payload, intent=intent, gate=gate, replaces=replaces,
                supersedes=supersedes, api_target=api_target, rewrite=rewrite, hosted=hosted, fold=fold)
        return _record(row), created

    def claim(self, *, epoch: int, session_id: str, gate: AdmissionGate = None,
              head: str | None | AnyHead = ANY_HEAD,
              local_binding: SessionBinding | None = None, reopen_local: bool = False) -> ClaimedAdmission | Literal[False] | None:
        with refused():
            row = store.claim_session_input(self._store.holder(), epoch=epoch, session_id=session_id, gate=gate,
                                            head=store._ANY_HEAD if head is ANY_HEAD else head,
                                            local_binding=local_binding, reopen_local=reopen_local)
        return row if row is None or row is False else _claimed(row)

    def hand_off(self, *, epoch: int, admission_id: str, generation: int, record: Mapping[str, Any],
                 transfers: Mapping[str, bool] | None = None) -> AdmissionRecord:
        with refused():
            return _record(store.hand_off_session_input(self._store.holder(), epoch=epoch, admission_id=admission_id,
                                                        generation=generation, record=dict(record), transfers=transfers))

    def update_resume_record(self, *, admission_id: str, record: Mapping[str, Any]) -> bool:
        with refused():
            return bool(store.update_resume_record(self._store.holder(), admission_id=admission_id, record=dict(record)))

    def resume_records(self) -> Mapping[str, Mapping[str, Any]]:
        with refused():
            return store.resume_records(self._store.holder())

    def resume_record(self, *, admission_id: str) -> Mapping[str, Any] | None:
        with refused():
            return store.resume_record(self._store.holder(), admission_id=admission_id)

    def return_claim(self, *, epoch: int, admission_id: str, generation: int,
                     queued_owner_epoch: int | None, resume: Mapping[str, Any] | None = None) -> AdmissionRecord:
        with refused():
            return _record(store.return_session_claim(self._store.holder(), epoch=epoch, admission_id=admission_id,
                                                      generation=generation, queued_owner_epoch=queued_owner_epoch,
                                                      resume=resume))

    def settle(self, *, epoch: int, admission_id: str, generation: int,
               outcome: Literal["completed", "interrupted", "rejected", "failed"],
               result: Mapping[str, Any] | None = None, transfers: Mapping[str, bool] | None = None,
               boundary: TurnBoundary | None = None) -> AdmissionRecord:
        with refused():
            return _record(store.settle_session_input(
                self._store.holder(), epoch=epoch, admission_id=admission_id, generation=generation, outcome=outcome,
                result=result, _transfers=transfers, boundary=boundary))

    def cancel(self, *, epoch: int, admission_id: str) -> AdmissionRecord:
        with refused():
            return _record(store.cancel_session_input(self._store.holder(), epoch=epoch, admission_id=admission_id))

    def steer(self, *, epoch: int, admission_id: str, generation: int) -> tuple[AdmissionRecord, bool]:
        with refused():
            row, created = store.steer_session_input(self._store.holder(), epoch=epoch, admission_id=admission_id,
                                                     generation=generation)
        return _record(row), created

    def steer_batch(self, *, epoch: int, admission_ids, generation: int) -> list[AdmissionRecord]:
        with refused():
            rows = store.steer_session_inputs(self._store.holder(), epoch=epoch, admission_ids=list(admission_ids),
                                              generation=generation)
        return [_record(row) for row in rows]

    def revert_steer(self, *, epoch: int, admission_id: str, generation: int) -> bool:
        with refused():
            return store.revert_steer_input(self._store.holder(), epoch=epoch, admission_id=admission_id,
                                            generation=generation)

    def mark_unknown(self, *, epoch: int, admission_id: str, generation: int,
                     transfers: Mapping[str, bool] | None = None) -> Literal["unknown", "terminal"]:
        with refused():
            return owner._mark_unknown(self._store.holder(), epoch=epoch, admission_id=admission_id,
                                       generation=generation, transfers=transfers)

    def rehome_queued(self, *, epoch: int, old_session_id: str, new_session_id: str, principal_prefix: str) -> list[str]:
        with refused():
            return store.rehome_queued_inputs(self._store.holder(), epoch=epoch, old_session_id=old_session_id,
                                              new_session_id=new_session_id, principal_prefix=principal_prefix)

    def retarget_local_automation(self, *, epoch: int, session_id: str, principal_id: str, old_targets: Iterable[str],
                                  new_target: str) -> list[str]:
        with refused():
            return store.retarget_local_automation(self._store.holder(), epoch=epoch, session_id=session_id,
                                                   principal_id=principal_id, old_targets=list(old_targets),
                                                   new_target=new_target)

    def recover(self, *, epoch: int, keep_epoch: int | None = None) -> int:
        with refused():
            return store.recover_session_inputs(self._store.holder(), epoch=epoch, keep_epoch=keep_epoch)

    def resolve_unknown(self, *, epoch: int, admission_id: str, generation: int, notice: str | None = None,
                        captured: CapturedResult | None = None) -> AdmissionRecord:
        with refused():
            return _record(store.resolve_unknown_session_input(
                self._store.holder(), epoch=epoch, admission_id=admission_id, generation=generation, notice=notice,
                _captured=None if captured is None else (captured.outcome, dict(captured.result))))

    def compact_api_payloads(self, *, admission_ids: Sequence[str]) -> int:
        with refused():
            return owner.compact_api_payloads(self._store.holder(), list(admission_ids))

    def unheld_media(self, references: Sequence[Mapping[str, Any]], *, after_id: int, retain_history: bool,
                     media_root: str) -> UnheldMedia:
        try:
            with refused():
                candidates, held = media.unheld_media(self._store.holder(), list(references), after_id=after_id,
                                                      retain_history=retain_history, media_root=media_root)
        except (KeyError, TypeError) as exc:  # a stored media reference without a path
            raise PermanentStoreError(f"admission media reference is corrupt: {exc!r}") from exc
        return UnheldMedia(candidates=tuple(candidates), held=frozenset(held))

    def record_retired_media(self, references: Sequence[Mapping[str, Any]]) -> None:
        with refused():
            media.record_retired_media(self._store.holder(), references)

    def drop_retired_candidates(self, keys: Sequence[str]) -> None:
        with refused():
            media.drop_retired_candidates(self._store.holder(), keys)

    # Reads

    def find(self, *, principal_id: str, session_id: str, request_id: str) -> AdmissionRecord | None:
        with refused():
            return _record(store.find_session_admission(self._store.holder(), principal_id=principal_id,
                                                        session_id=session_id, request_id=request_id))

    def match(self, *, request_id: str | None = None, admission_id: str | None = None, principal_id: str | None = None,
              session_id: str | None = None, include_retired: bool = False) -> list[AdmissionRecord]:
        with refused():
            rows = owner.match_admissions(self._store.holder(), include_retired=include_retired, request_id=request_id,
                                          admission_id=admission_id, principal_id=principal_id, session_id=session_id)
        return [_record(row) for row in rows]

    def resume_token(self, *, session_id: str, include_lineage: bool = False) -> object | None:
        holder = self._store.attached_holder_nowait()
        if holder is None or holder._pinned_read_conn() is None:
            return None
        try:
            token = self._resume_rows(holder, holder._pinned_read_conn(), session_id)
            return token if token is not None and (include_lineage or not token[-1]) else None
        except sqlite3.Error:
            return None

    @staticmethod
    def _resume_lineage(conn, session_id, root):
        import json
        from ..conversation._store.compression import _chain_step_sql

        try:
            receipt = json.loads(root[0])
            lineage = receipt.get('lineage', [session_id]) if isinstance(receipt, dict) else None
            if (not isinstance(lineage, list) or not lineage or lineage[0] != session_id
                    or receipt['session_id'] != session_id or receipt['entry']['session_id'] != lineage[-1]):
                return None
        except (ValueError, TypeError, KeyError):
            return None
        if len(lineage) == 1:
            return () if root['end_reason'] != 'compression' else None
        rows = conn.execute(f"""SELECT s.id, s.parent_session_id, s.end_reason, s.model_config, s.source,
                s.session_key, s.chat_id, s.user_id, s.transcript_revision, r.revision,
                ({_chain_step_sql('s.id')})
            FROM json_each(?) j JOIN sessions s ON s.id=j.value
            LEFT JOIN session_listing_revisions r ON r.session_id=s.id
            WHERE {not_trashed_sql('s')} ORDER BY j.key""", (json.dumps(lineage),))
        segments = tuple(map(tuple, rows))
        if len(segments) != len(lineage):
            return None
        for index, segment in enumerate(segments):
            if segment[0] != lineage[index] or (index and segment[1] != lineage[index - 1]):
                return None
        return segments

    @staticmethod
    def _resume_rows(holder, conn, session_id):
        from ..conversation._store.local import POLICY_PREFIX
        from ..conversation._store.local_migration import LEGACY_PREFIX
        root = conn.execute(f"""SELECT p.value, l.value, e.epoch, e.instance_id, r.revision, s.*
            FROM sessions s JOIN state_meta p ON p.key=?
            LEFT JOIN state_meta l ON l.key=?
            JOIN runtime_epoch e ON e.singleton=1
            LEFT JOIN session_listing_revisions r ON r.session_id=s.id
            WHERE s.id=? AND {not_trashed_sql('s')} AND s.parent_session_id IS NULL
                AND (SELECT count(*) FROM sqlite_master WHERE type='trigger' AND name IN (
                    'messages_listing_revision_insert','messages_listing_revision_delete',
                    'messages_listing_revision_update','messages_transcript_revision_update',
                    'messages_display_revision_update','messages_resume_revision_update',
                    'messages_listing_revision_replace_insert','messages_listing_revision_replace_update',
                    'messages_resume_order_update'))=9""",
            (POLICY_PREFIX + session_id, LEGACY_PREFIX + session_id, session_id)).fetchone()
        if root is None:
            return None
        segments = SQLiteAdmissionRepository._resume_lineage(conn, session_id, root)
        if segments is None:
            return None
        # Fetch the exact bounded FIFO separately: a join would repeat a large
        # frozen policy and session for every pending input.
        pending = conn.execute("SELECT * FROM session_admissions WHERE target_session_id=? "
                               "AND status IN ('queued','started','unknown') ORDER BY seq", (session_id,))
        return holder, session_id, tuple(root), tuple(map(tuple, pending)), segments

    def resume_check(self, *, session_id: str, token: object):
        return self._leased_check(session_id, token, self._resume_rows)

    def publication_token(self, *, session_id: str) -> object | None:
        holder = self._store.attached_holder_nowait()
        if holder is None or holder._pinned_read_conn() is None:
            return None
        try:
            return self._publication_rows(holder, holder._pinned_read_conn(), session_id)
        except sqlite3.Error:
            return None  # The original generation fence remains mandatory.

    @staticmethod
    def _publication_rows(holder, conn, session_id):
        # Compare every visible input in one statement. Keep large inputs and
        # multiple pending rows on the normal generation fence.
        rows = conn.execute(f'''SELECT s.source, s.created_source, s.runtime_revision,
                    s.runtime_generation, (SELECT epoch FROM runtime_epoch WHERE singleton=1),
                    a.seq, a.admission_id, a.request_id, a.principal_id, a.intent, a.status,
                    a.outcome, a.owner_epoch, a.generation,
                    CASE WHEN length(CAST(a.payload_json AS BLOB)) <= 16384 THEN a.payload_json END
                    FROM sessions s LEFT JOIN session_admissions a INDEXED BY session_admissions_pending
                    ON a.target_session_id=s.id
                    AND a.status IN ('queued','started','unknown')
                    WHERE s.id=? AND {not_trashed_sql('s')} LIMIT 2''', (session_id,)).fetchall()
        if len(rows) != 1 or (rows[0]['seq'] is not None and rows[0][-1] is None):
            return None
        return holder, session_id, tuple(rows[0])

    def publication_check(self, *, session_id: str, token: object):
        return self._leased_check(session_id, token, self._publication_rows, length_limit=65536)

    @staticmethod
    def _reserve_publication(holder, refresh, offer, released):
        """Buy one short handoff under WAL churn without lending the writer
        or its mutex to the event loop. The reservation never mutates state.
        The original reader still validates every byte and fences publication,
        including when the reservation expires before the owner can run.
        """
        from contextlib import closing
        from time import monotonic
        from .._state.dbfile import _connect_tracked_db

        path = holder.db_path
        try:
            with closing(_connect_tracked_db(path.resolve().as_uri() + '?mode=rw', tracking_path=path,
                                             uri=True, timeout=.05, isolation_level=None)) as fence:
                if fence.execute('PRAGMA journal_mode').fetchone()[0] != 'wal':
                    return
                fence.execute('BEGIN IMMEDIATE')
                try:
                    deadline = monotonic() + .05
                    offer(refresh)
                    released.wait(max(0., deadline - monotonic()))
                finally:
                    fence.rollback()
        except sqlite3.Error:
            # Busy, retired or unavailable: drop the lease and retry with
            # normal generation backoff, never publish on this result alone.
            return

    @contextmanager
    def _leased_check(self, session_id, token, read_rows, *, length_limit=None):
        # The earlier pin has ended. Re-read only this session off-loop, then
        # keep this read-only WAL connection checked out (no open transaction)
        # through publication. data_version is comparable only on that reader.
        holder = self._store.attached_holder_nowait()
        if holder is None or holder._pinned_read_conn() is not None or token is None:
            yield None
            return
        with holder._read_ctx(pooled_only=True) as conn:
            if conn is None or conn.in_transaction:
                yield None
                return
            previous = conn.execute('PRAGMA busy_timeout').fetchone()[0]
            active = True
            before = None

            def version():
                return conn.total_changes, conn.execute('PRAGMA main.data_version').fetchone()[0]

            def usable():
                return active and holder is self._store.attached_holder_nowait() and not conn.in_transaction

            def unchanged():
                try:
                    return usable() and version() == before
                except sqlite3.Error:
                    return False

            def refresh():
                nonlocal before
                before = None
                try:
                    if not usable():
                        return False
                    # Sample BEFORE the SELECT. A commit during or after the read
                    # must invalidate the result at the next owner-loop check.
                    candidate = version()
                    # Publication only accepts small shapes. A resume must handle
                    # the same full records as its original off-loop projection.
                    if length_limit is not None:
                        limit = conn.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
                        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, min(limit, length_limit))
                    try:
                        if read_rows(holder, conn, session_id) != token or not usable():
                            return False
                    finally:
                        if length_limit is not None:
                            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, limit)
                    before = candidate
                    return True
                except sqlite3.Error:
                    return False
            try:
                conn.execute('PRAGMA busy_timeout=0')
                from functools import partial
                reserve = partial(self._reserve_publication, holder, refresh)
                yield PublicationCheck(unchanged, refresh, reserve) if refresh() else None
            finally:
                active = False
                conn.execute(f'PRAGMA busy_timeout={int(previous)}')

    def list(self, *, session_id: str, pending_only: bool = True) -> list[AdmissionRecord]:
        with refused():
            rows = store.list_session_admissions(self._store.holder(), session_id=session_id, pending_only=pending_only)
        return [_record(row) for row in rows]

    def get(self, *, admission_id: str) -> AdmissionRecord | None:
        with refused():
            return _record(store.get_session_admission(self._store.holder(), admission_id=admission_id))

    def latest_admission(self, *, session_id: str, payload_marker: str) -> AdmissionRecord | None:
        with refused():
            return _record(store.latest_session_admission(self._store.holder(), session_id=session_id,
                                                          payload_marker=payload_marker))

    def automation_admission(self, *, session_id: str, identity: str) -> AdmissionRecord | None:
        with refused():
            return _record(store.automation_session_admission(self._store.holder(), session_id=session_id,
                                                              identity=identity))

    def settled_result(self, *, admission_id: str, epoch: int | None = None,
                       generation: int | None = None) -> AdmissionResult | None:
        if (epoch is None) != (generation is None):
            raise ValueError("settled_result takes epoch and generation together or not at all")
        with refused():
            if epoch is None:
                found = owner.admission_result(self._store.holder(), admission_id)
            else:
                found = owner.finish_result_precheck(self._store.holder(), epoch=epoch, admission_id=admission_id,
                                                     generation=generation)
        return None if found is None else AdmissionResult(record=_record(found[0]), result=found[1])

    def retired_replay(self, *, epoch: int, principal_id: str, session_id: str, request_id: str,
                       payload: Mapping[str, Any],
                       intent: Literal["queue", "steer", "redirect"] = "queue") -> AdmissionRecord | None:
        with refused():
            return _record(retry_terminal_admission(self._store.holder(), epoch=epoch, principal_id=principal_id,
                                                    session_id=session_id, request_id=request_id, payload=payload,
                                                    intent=intent))

    def pending_targets(self, *, statuses: frozenset[str], principal_id: str | None = None) -> frozenset[str]:
        with refused():
            return owner.pending_targets(self._store.holder(), statuses=statuses, principal_id=principal_id)

    def list_unknown(self) -> list[AdmissionRecord]:
        with refused():
            return [_record(row) for row in owner.list_unknown(self._store.holder())]

    def has_pending(self, *, session_ids: Sequence[str] = (), statuses: frozenset[str] | None = None) -> bool:
        with refused():
            return owner.has_pending(self._store.holder(), session_ids=tuple(session_ids), statuses=statuses)

    def ledger_busy(self, session_id: str, target: str) -> bool:
        with refused():
            return owner._busy(self._store.holder(), session_id, target)

    def webhook_ingress_payloads(self, *, chat_id: str) -> list[Mapping[str, Any]]:
        with refused():
            return owner.webhook_ingress_payloads(self._store.holder(), chat_id)

    def unfinalized_webhook_admissions(self) -> list[str]:
        with refused():
            return owner.unfinalized_webhook_admissions(self._store.holder())

    def terminal_ids(self, admission_ids: Sequence[str]) -> frozenset[str]:
        with refused():
            return owner.terminal_ids(self._store.holder(), admission_ids)

    def api_compaction_candidates(self) -> list[str]:
        with refused():
            return owner.api_compaction_candidates(self._store.holder())

    def history_mentions(self, references: Sequence[Mapping[str, Any]]) -> tuple[int, frozenset[str]]:
        with refused():
            watermark, mentioned = media.history_mentions(self._store.holder(), list(references))
        return watermark, frozenset(mentioned)

    def settled_media(self) -> list[Sequence[Mapping[str, Any]]]:
        with refused():
            return media.settled_media(self._store.holder())

    def retired_candidates(self, kind: Literal["media", "spillover"]) -> list[tuple[str, Any]]:
        with refused():
            return media.retired_candidates(self._store.holder(), kind)


register_repository("admissions", SQLiteAdmissionRepository, {"durable_admissions": True})
