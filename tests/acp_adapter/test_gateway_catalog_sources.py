"""``sessions.acp_list_sources`` widens session/list to chats other surfaces started."""
import pytest

from acp_adapter.catalog import catalog_sessions
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


def _store(home, workspace):
    with open_persistence(profile_scope(home=home)) as db:
        for sid, source, created in (('editor-thread', 'local', 'acp'), ('tui-chat', 'local', 'tui'),
                                     ('desktop-chat', 'local', 'desktop'), ('hub-chat', 'gui', None),
                                     ('cli-chat', 'local', 'cli'), ('telegram-chat', 'telegram', None)):
            seed_session(db, sid, source, cwd=str(workspace))
            if created:
                raw_holder(db)._execute_write(lambda conn, sid=sid, created=created: conn.execute(
                    'UPDATE sessions SET created_source = ? WHERE id = ?', (created, sid)))
            seed_messages(db, sid, {'role': 'user', 'content': 'saved turn'})
        seed_session(db, 'other-folder', 'tui', cwd=str(home / 'elsewhere'))
        seed_messages(db, 'other-folder', {'role': 'user', 'content': 'saved turn'})
    return home


def _listed(home, cwd):
    return {row['session_id'] for row in catalog_sessions(home, cwd)}


@pytest.mark.parametrize('config', [None, 'sessions:\n  show_subagents: false\n',
                                    'sessions:\n  acp_list_sources: []\n'])
def test_default_lists_editor_threads_only(tmp_path, config):
    if config is not None:
        (tmp_path / 'config.yaml').write_text(config)
    assert _listed(_store(tmp_path, tmp_path), str(tmp_path)) == {'editor-thread'}


def test_configured_sources_list_tui_desktop_and_cli_chats_in_the_folder(tmp_path):
    (tmp_path / 'config.yaml').write_text('sessions:\n  acp_list_sources: [acp, tui, gui, cli]\n')
    home = _store(tmp_path, tmp_path)
    assert _listed(home, str(tmp_path)) == {'editor-thread', 'tui-chat', 'desktop-chat', 'hub-chat', 'cli-chat'}
    assert 'other-folder' in _listed(home, None)
    assert 'telegram-chat' not in _listed(home, None)
