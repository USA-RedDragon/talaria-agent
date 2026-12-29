import logging
from threading import Lock
from time import monotonic

from agent.phase_cpu import count_event

PREFIX = 'diagnostic.revision_views.'
WORKER_PHASE = 'gateway.rpc.session.list.worker'
SHADOW_PHASE = 'gateway.rpc.session.list.shadow'
VIEW_PHASE = 'gateway.rpc.session.list.view'
_WARN_INTERVAL_S = 300
_warn_lock = Lock()
_last_warning = {}
_logger = logging.getLogger(__name__)


def note(mode, outcome, reason=None, *, detail=None):
    name = PREFIX + mode + '.' + outcome
    if reason is not None:
        name += '.' + reason
    if detail is not None:
        name += '.' + detail
    count_event(name)
    if outcome != 'mismatches':
        return
    with _warn_lock:
        now = monotonic()
        if now - _last_warning.get(reason, float('-inf')) < _WARN_INTERVAL_S:
            return
        _last_warning[reason] = now
    _logger.warning('revision view mismatch reason=%s', reason)


def totals(rows, mode):
    prefix = f'{PREFIX}{mode}.'
    result = ({'comparisons': 0, 'matches': 0, 'mismatches': {}, 'skipped': {}} if mode == 'shadow'
              else {'served_hits': 0, 'served_fresh': 0, 'fallbacks': {}, 'skipped': {}})
    for name, row in rows.items():
        if name.startswith(prefix):
            field, _, reason = name[len(prefix):].partition('.')
            if reason:
                reason, _, detail = reason.partition('.')
                if detail:
                    result.setdefault('uncertain', {})[detail] = row['count']
                result[field][reason] = result[field].get(reason, 0) + row['count']
            else:
                result[field] = row['count']
    if mode == 'shadow':
        result['comparisons'] = result['matches'] + sum(result['mismatches'].values())
    return result
