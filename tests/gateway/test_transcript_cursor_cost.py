from gateway.session_stored_reads import _decode_cursor, read_transcript
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.legacy_seed import create_session
from tests.fixtures.storage_holder import raw_holder


def test_advancing_page_work_is_independent_of_inactive_history(tmp_path):
    sid = 'long-parent'
    binding = (sid, None, 'oldest')
    with open_persistence(profile_scope(home=tmp_path)) as db:
        create_session(db, sid, source='cli')
        holder = raw_holder(db)

        def page(held):
            return read_transcript(db, sid, [sid], binding, held, 8, profile_home=str(tmp_path), inline_images=False)

        def measure(start, stop):
            holder._execute_write(lambda conn: conn.execute('''
                WITH RECURSIVE seq(i) AS (SELECT ? UNION ALL SELECT i+1 FROM seq WHERE i < ?)
                INSERT INTO messages(session_id, role, content, timestamp, active, compacted, display_order, display_identity)
                SELECT ?, 'assistant', 'row ' || i, i, 0, i <= 64, i, CAST(i AS BLOB) FROM seq
            ''', (start, stop, sid)))
            held = _decode_cursor(page(None)['next_cursor'], binding)
            steps = 0

            def progress():
                nonlocal steps
                steps += 100
                return 0

            with db.messages.read_snapshot() as snapshot, holder._read_ctx() as conn:
                assert snapshot.pinned
                conn.set_progress_handler(progress, 100)
                try:
                    result = page(held)
                finally:
                    conn.set_progress_handler(None, 0)
            assert not result['reset']
            assert _decode_cursor(result['next_cursor'], binding)['state'][1] == stop
            assert [row['text'] for row in result['rows']] == [f'row {i}' for i in range(9, 17)]
            return result['rows'], steps

        small, small_steps = measure(1, 10_000)
        large, large_steps = measure(10_001, 200_000)
        assert small == large
        assert 0 < large_steps <= small_steps * 2
