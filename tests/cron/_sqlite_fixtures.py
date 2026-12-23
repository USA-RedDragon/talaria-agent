"""SQLite fixtures for tests that simulate interrupted workers or legacy data."""

from typing import cast

from cron import delivery_queue, executions, incidents
from persistence.sqlite.cron._delivery import SQLiteCronDelivery
from persistence.sqlite.cron._executions import SQLiteCronExecutions
from persistence.sqlite.cron._incidents import SQLiteCronIncidents


def execution_transaction():
    return cast(SQLiteCronExecutions, executions._repository())._transaction()


def delivery_transaction():
    return cast(SQLiteCronDelivery, delivery_queue._repository())._transaction()


def delivery_connection():
    return cast(SQLiteCronDelivery, delivery_queue._repository())._connect()


def incident_transaction():
    return cast(SQLiteCronIncidents, incidents._repository())._transaction()
