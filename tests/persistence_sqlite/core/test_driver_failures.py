import sqlite3

import pytest

from persistence.core import errors
from storage_errors import store_failure_info
from persistence.sqlite._backend import translated


@pytest.mark.parametrize(('error', 'flags'), [
    (sqlite3.ProgrammingError, (True, True, False, True)),
    (sqlite3.InterfaceError, (True, False, False, True)),
    (sqlite3.OperationalError, (True, True, True, False)),
    (sqlite3.IntegrityError, (True, True, False, False)),
    (sqlite3.Error, (True, False, False, False)),
])
def test_translated_failure_preserves_disposition(error, flags):
    original = error('example')
    with pytest.raises(errors.PersistenceError) as raised, translated():
        raise original
    assert raised.value.__cause__ is original
    for failure in (raised.value, original):
        info = store_failure_info(failure)
        assert (info.driver, info.database, info.operational, info.programming) == flags


def test_unrelated_error_is_not_a_driver_failure():
    assert not store_failure_info(ValueError('database is locked')).driver


def test_diagnostic_contract_is_bound_to_the_backend():
    from persistence_assembly import storage_diagnostics

    assert isinstance(storage_diagnostics(), errors.StorageDiagnostics)


@pytest.mark.parametrize(('cause', 'field'), [
    (sqlite3.InterfaceError('Error binding parameter 1'), 'row_rejected'),
    (sqlite3.OperationalError('no such table: sessions'), 'missing_table'),
    (sqlite3.OperationalError('no more rows available'), 'exhausted'),
    (sqlite3.DatabaseError('database disk image is malformed'), 'malformed'),
])
def test_driver_messages_are_classified_before_they_reach_callers(cause, field):
    with pytest.raises(errors.PersistenceError) as raised, translated():
        raise cause
    assert getattr(store_failure_info(raised.value), field)
    assert not getattr(store_failure_info(sqlite3.OperationalError('unrelated')), field)
