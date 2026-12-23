"""Only repositories own the session database. These other files have independent formats."""

import ast
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Kanban boards (including task recovery and the idle-exit check), not transcripts.
BOARDS = {
    'agent/kanban_turn_recovery.py', 'gateway/kanban_watchers_dispatcher.py',
    'gateway/run_idle_exit.py', 'gateway/session_kanban.py', 'tui_gateway/session_notifications.py',
    'hermes_cli/kanban.py', 'hermes_cli/kanban_boards.py', 'hermes_cli/kanban_db.py',
    'hermes_cli/kanban_db_connect.py', 'hermes_cli/kanban_db_context.py',
    'hermes_cli/kanban_db_default_assignee.py', 'hermes_cli/kanban_db_dispatch.py',
    'hermes_cli/kanban_db_graph.py', 'hermes_cli/kanban_db_notify.py',
    'hermes_cli/kanban_db_workspace.py', 'hermes_cli/kanban_ops.py',
    'hermes_cli/kanban_owner_recovery.py', 'hermes_cli/kanban_pr_acceptance_store.py',
    'hermes_cli/kanban_swarm.py', 'hermes_cli/kanban_transfer.py', 'plugins/kanban/dashboard/plugin_api.py',
    'evals/kanban_graph_identity.py', 'evals/kanban_pr_acceptance_live.py', 'evals/kanban_scope_probe.py',
}
# Isolated test stores, intentional schema faults, offline forensic copies and an in-memory search benchmark.
FIXTURES = {
    'evals/acp_empty_session_wire.py', 'evals/compaction/runner.py',
    'evals/compaction/scripts/reconstruct_lineage.py', 'evals/delivery_flood_wire.py',
    'evals/gateway/session_time_persistence_controls.py', 'evals/gateway_failure_ownership/probe.py',
    'evals/postmortem/forensics/common.py', 'evals/postmortem/forensics/goal_loop.py',
    'evals/postmortem/review_probes/goal_repaste_probe.py', 'evals/session_search_schema/fixtures.py',
    'evals/shared_gateway/search_readonly_ab.py',
}
LOCAL = {
    # Private application ledgers and caches.
    'agent/verification_evidence.py', 'cron/delivery_queue.py', 'cron/executions.py', 'cron/incidents.py',
    'cron/notepad.py', 'cron/occurrences.py', 'hermes_cli/data_cleanup_holders.py', 'hermes_cli/projects_db.py',
    'gateway/platforms/api_server_response_store.py', 'gateway/platforms/api_server_run_idempotency.py',
    # The telemetry outbox and its local smoke probes.
    'hermes_cli/observability/relay_shared_metrics.py',
    'hermes_cli/observability/shared_metrics.py', 'hermes_cli/observability/shared_metrics_install_run.py',
    'hermes_cli/observability/shared_metrics_sender.py', 'scripts/e2e_shared_metrics_staging.py',
    'scripts/smoke_nemo_relay_shared_metrics.py',
    # External database formats and plugin-private databases.
    'hermes_cli/browser_connect.py', 'tools/browser_real_profile_logins.py', 'tools/read_extract.py',
    'optional-skills/mcp/fastmcp/templates/database_server.py', 'plugins/plugin_storage.py',
    'plugins/memory/retaindb/__init__.py', 'plugins/platforms/matrix/adapter.py',
    # SQLite file utilities, runtime diagnostics and backup of non-store files.
    'sqlite_support.py', 'hermes_cli/sqlite_safe_read.py', 'hermes_cli/sqlite_util.py',
    'hermes_cli/doctor_platform.py', 'hermes_cli/backup_integrity.py', 'hermes_cli/backup_restore.py',
}
DRIVERS = {'sqlite3', '_sqlite3', 'aiosqlite'}
SQLITE_FILE_HELPERS = {'sqlite_support', 'hermes_cli.sqlite_safe_read', 'hermes_cli.sqlite_util'}
FILE_HELPER_ONLY = {
    # Protect user-selected references/downloads from being read while a SQLite file is live.
    'agent/context_references.py', 'cron/lifecycle_guard.py', 'hermes_cli/web_routers/files.py',
    # Diagnose and maintain physical SQLite files, not logical session rows.
    'hermes_cli/backup.py', 'hermes_cli/doctor_state.py', 'hermes_cli/sessions_cmd_journal_mode.py',
    # Setup records the user consent change in the telemetry spool; notice copy reads text markers only.
    'hermes_cli/setup.py', 'storage_user_copy.py',
}
RAW = {'_read_ctx', '_execute_write', '_read_conn', '_write_conn', '_read_pool', '_raw_connection', 'raw_connection'}
STORE_SQL = re.compile(r'\b(?:FROM|JOIN|INTO|UPDATE|TABLE)\s+["`\[]?(?:messages(?:_fts\w*)?|sessions|state_meta|hosted_rooms|session_admissions|worker_executions)\b', re.IGNORECASE)


# These names refer to the CLI's RPC transport, not database handles.
RPC = {
    'hermes_cli/cli_init_mixin.py', 'hermes_cli/cli_loops_mixin.py', 'hermes_cli/cli_session_mixin.py',
    'hermes_cli/cli_snapshot.py', 'hermes_cli/gateway_automation.py', 'hermes_cli/gateway_owner_restart.py',
    'hermes_cli/gateway_queue.py', 'hermes_cli/gateway_side.py', 'hermes_cli/gateway_tools_notify.py',
}


def _driver(name, path):
    return (name in SQLITE_FILE_HELPERS and path not in FILE_HELPER_ONLY) or name.partition('.')[0] in DRIVERS or (
        path != 'persistence_assembly.py' and (name == 'persistence.sqlite' or name.startswith('persistence.sqlite.'))
    )


def _raw(node, path):
    if isinstance(node, ast.Import):
        return any(_driver(name.name, path) for name in node.names)
    if isinstance(node, ast.ImportFrom):
        module = node.module or ''
        if node.level == 1 and Path(path).parent == Path('hermes_cli'):
            module = f'hermes_cli.{module}' if module else 'hermes_cli'
        return _driver(module, path) or (
            module in {'hermes_cli', 'persistence'} and any(_driver(f'{module}.{n.name}', path) for n in node.names)
        )
    if isinstance(node, ast.Attribute):
        if node.attr in RAW:
            return True
        receiver = getattr(node.value, 'id', getattr(node.value, 'attr', ''))
        if node.attr == '_conn' and not path.startswith('acp_adapter/'):
            return True
        if node.attr == 'connection' and receiver == 'store' and path in RPC:
            return False
        if node.attr in {'_conn', 'conn', '_connection', 'connection', '_holder'}:
            return receiver in {'store', 'db', '_db', '_store', 'holder', 'persistence', 'session_db'}
        return node.attr in {'cursor', 'execute', 'executemany', 'executescript'} and receiver in {
            'store', 'db', '_db', 'con', 'connection', '_connection', 'conn', '_conn', 'cursor', 'cur', 'session_db',
        }
    if isinstance(node, ast.Call):
        name = getattr(node.func, 'id', getattr(node.func, 'attr', ''))
        if name in {'raw_holder', 'cursor', 'executescript', 'executemany'}:
            return True
        if name in {'__import__', 'import_module'} and node.args:
            return _driver(str(getattr(node.args[0], 'value', '')), path)
        if name == 'getattr' and len(node.args) > 1:
            if (path, getattr(node.args[0], 'id', '')) in {
                ('acp_adapter/gateway_server.py', 'conn'), ('plugins/platforms/discord/adapter.py', 'socket'),
            } and getattr(node.args[1], 'value', None) == '_conn':
                return False
            return getattr(node.args[1], 'value', None) in RAW | {'_conn'}
        if name == 'execute' and node.args:
            sql = node.args[0]
            if isinstance(sql, ast.JoinedStr) and sql.values:
                sql = sql.values[0]
            return bool(re.match(r'\s*(?:SELECT|INSERT|DELETE|REPLACE|PRAGMA|UPDATE|CREATE|ALTER|DROP|WITH)\b', str(getattr(sql, 'value', '')), re.IGNORECASE))
    return False


def _violations(source, path):
    if not re.search(r'sqlite|conn|cursor|execute|_holder|_read_ctx|_read_pool', source):
        return set()
    allowed = path in BOARDS | FIXTURES | LOCAL
    lines = set()
    for node in ast.walk(ast.parse(source, filename=path)):
        if not allowed and _raw(node, path):
            lines.add(node.lineno)
        if allowed and path not in FIXTURES and isinstance(node, ast.Constant) and isinstance(node.value, str):
            if STORE_SQL.search(node.value):
                lines.add(node.lineno)
    return lines


@pytest.mark.parametrize('source', [
    'import sqlite3 as db', 'from sqlite3.dbapi2 import connect', 'import _sqlite3',
    'importlib.import_module("sqlite3")', 'store._conn', 'db.conn.cursor()', 'store._read_ctx()',
    'raw_holder(store)', 'getattr(db, "_conn")', 'x.execute("SELECT * FROM messages")',
    'holder._execute_write(callback)', 'conn.execute(sql)', 'store.raw_connection()',
    'session_store._conn', 'db._read_ctx()', 'db._holder', 'from persistence.sqlite import SQLiteBackend',
    'from persistence import sqlite', 'import persistence.sqlite._holder',
    'import sqlite_support', 'from hermes_cli.sqlite_util import open_db',
    'from hermes_cli import sqlite_safe_read', 'importlib.import_module("hermes_cli.sqlite_util")',
])
def test_boundary_detects_raw_store_access(source):
    assert _violations(source, 'new.py') == {1}


def test_boundary_detects_relative_import_of_sqlite_helper():
    assert _violations('from . import sqlite_util', 'hermes_cli/new.py') == {1}


def test_file_helper_exception_does_not_allow_driver():
    assert _violations('import sqlite3\nfrom hermes_cli.sqlite_safe_read import offline_file_access',
                       'agent/context_references.py') == {1}


def test_discord_transport_exception_does_not_allow_driver():
    path = 'plugins/platforms/discord/adapter.py'
    assert _violations('getattr(socket, "_conn", None)\nimport sqlite3\ngetattr(store, "_conn", None)', path) == {2, 3}


def test_application_uses_persistence_contracts():
    failures = []
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {'tests', '.git', '.venv', 'venv', 'node_modules', '__pycache__'}]
        if Path(directory) == ROOT:
            dirs.remove('persistence')
        for name in files:
            if not name.endswith('.py'):
                continue
            file = Path(directory) / name
            relative = file.relative_to(ROOT).as_posix()
            for line in sorted(_violations(file.read_text(encoding='utf-8'), relative)):
                failures.append(f'{relative}:{line}')
    assert not failures, '\n'.join(failures)
