"""The store holder's ``state_meta`` prefix read returns nothing for an empty prefix."""
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


def test_empty_prefix(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.state_meta.set("loop:s1", "1")
        assert raw_holder(store).list_meta_prefix("") == []

def test_watcher_reads_skip_unrelated_metadata_in_row_order(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        holder = raw_holder(store)
        prefixes = ("goal:", "loop:", "heartbeat:")
        for prefix in prefixes:
            for key in (prefix + "z", prefix.upper() + "a", prefix + "a"):
                store.state_meta.set(key, key)
        holder._execute_write(lambda conn: conn.executemany(
            "INSERT INTO state_meta VALUES (?, ?)",
            ((f"unrelated:{i}", "payload") for i in range(4000)),
        ))
        work = []

        def measured(sql, params):
            with holder._read_ctx() as conn:
                conn.set_progress_handler(lambda: work.append(1), 100)
                try:
                    return conn.execute(sql, params).fetchall()
                finally:
                    conn.set_progress_handler(None, 0)

        monkeypatch.setattr(holder, "_read_all", measured)
        for prefix in prefixes:
            keys = [prefix + "z", prefix.upper() + "a", prefix + "a"]
            assert holder.list_meta_prefix(prefix) == [(key, key) for key in keys]
        assert len(work) < 50
