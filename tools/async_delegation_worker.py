"""Process-bound worker ledger routing through the existing durable outbox.

Binding is private runtime wiring, not model tool surface or a storage fallback.
Fresh executor/helper threads retain the registered interpreter's owner boundary.
"""
import os
import threading

from agent.runtime_session_store import WorkerPersistenceError, call_off_event_loop, is_worker_process

_store = None
_lock = threading.Lock()


def bind_worker_delegation_store(store):
    global _store
    if not is_worker_process() or store.scope['pid'] != os.getpid():
        raise WorkerPersistenceError('permission_denied')
    with _lock:
        if _store is not None and _store is not store:
            raise WorkerPersistenceError('worker_delegation_already_bound')
        _store = store


def worker_ledger():
    if not is_worker_process():
        return None
    with _lock:
        if _store is None or _store.scope['pid'] != os.getpid():
            raise WorkerPersistenceError('worker_delegation_ledger_unbound')
        return WorkerDelegationLedger(_store)


def require_ledger_owner():
    if is_worker_process():
        raise WorkerPersistenceError('worker_delegation_owner_only')


class WorkerDelegationLedger:
    def __init__(self, store):
        self.store = store

    def dispatch(self, record):
        if record.get('parent_session_id') != self.store.scope['session_id']:
            raise WorkerPersistenceError('permission_denied')
        from tools.async_delegation import _ROUTING_KEYS
        if any(record.get(key) for key in _ROUTING_KEYS):
            raise WorkerPersistenceError('unsupported_producer')
        # Reached from a tool callback, on Relay's loop (#139029).
        return call_off_event_loop(self.store._apply, 'delegation.dispatch', {
            key: record.get(key, '') for key in ('delegation_id', 'parent_session_id', 'session_key',
                'origin_ui_session_id', 'origin_session_id', 'dispatched_at')} | {'task': {
            key: record[key] for key in ('goal', 'goals', 'context', 'toolsets', 'role', 'model', 'is_batch', 'task_indexes')
            if key in record}})['value']

    def complete(self, event, result, delivery='pending'):
        return self.store._apply('delegation.complete', {'event': event, 'result': result}
                                 | ({'delivery': delivery} if delivery != 'pending' else {}))['value']

    def child(self, delegation_id, entry):
        return self.store._apply('delegation.child', {'delegation_id': delegation_id, 'entry': entry})['value']

    def read(self, delegation_id):
        return self.store._apply('delegation.read', {'delegation_id': delegation_id})['value']

    def _inbox(self, parent_session_id, operation, **payload):
        if not parent_session_id or parent_session_id != self.store.scope['session_id']:
            raise WorkerPersistenceError('permission_denied')
        # Echo the expected parent so a rotation between this check and the
        # outbox write cannot silently redirect the operation to another inbox.
        return call_off_event_loop(self.store._apply, operation,
                                   {'parent_session_id': parent_session_id, **payload})['value']

    def pending_results(self, parent_session_id, limit=10):
        if type(limit) is not int:
            raise WorkerPersistenceError('invalid_params')
        rows = self._inbox(parent_session_id, 'delegation.pending_results', limit=limit)
        from persistence.authority.coordination import DelegationResultReceipt
        return [DelegationResultReceipt(**row) for row in rows]

    def ack_result(self, parent_session_id, receipt_id):
        # A rejected RPC leaves a pending receipt, blocking every later write.
        if not isinstance(receipt_id, str) or not 1 <= len(receipt_id) <= 512:
            raise WorkerPersistenceError('invalid_params')
        return self._inbox(parent_session_id, 'delegation.ack_result', receipt_id=receipt_id)

    def claim(self, delegation_id, claim_id):
        return self.store._apply('delegation.claim', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def ack(self, delegation_id, claim_id):
        return self.store._apply('delegation.ack', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def defer(self, delegation_id, claim_id):
        return self.store._apply('delegation.defer', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def release(self, delegation_id, claim_id):
        return self.store._apply('delegation.release', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def drop(self, delegation_id, claim_id):
        return self.store._apply('delegation.drop', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def unscheduled(self, delegation_id):
        return call_off_event_loop(self.store._apply, 'delegation.unscheduled', {'delegation_id': delegation_id})['value']
