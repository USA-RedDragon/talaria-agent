from contextlib import contextmanager
from contextvars import ContextVar


_schema = ContextVar('picker_schema', default=None)


@contextmanager
def picker_schema(stamp):
    token = _schema.set(stamp)
    try:
        yield
    finally:
        _schema.reset(token)


def scoped_memo(holder, key, factory):
    stamp = _schema.get()
    if stamp is None:
        return None
    prior = holder.__dict__.get(key)
    if prior is not None and prior[0] == stamp:
        return prior[1]
    memo = factory()
    holder.__dict__[key] = stamp, memo
    return memo
