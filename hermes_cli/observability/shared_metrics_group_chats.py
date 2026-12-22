"""Group chat counts for the daily install snapshot (``hermes.install.snapshot``).

A gateway keeps the group chats it hosts in its profile's ``state.db``; a standalone ``hermes serve``
keeps its own in the root ``shared-state.db`` until the root profile's gateway takes them over. Each
profile's snapshot counts its gateway's group chats and the root profile's also counts the standalone
ones not yet handed over, so each group chat is counted once. The stores are only read: a missing one
reads zero and is never created, and one that cannot be read leaves the fields out rather than
reporting a false zero. Only four bucketed counts leave the machine; never a room id, name, member,
link target or message text.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

# The contract builds the closed dimension sets from these names (``SIZE_BUCKETS`` each).
GROUP_CHAT_SNAPSHOT_FIELDS = (
    "group_chat_count_bucket", "group_chat_active_7d_count_bucket",
    "group_chat_created_7d_count_bucket", "group_chat_peer_count_bucket",
)
_WINDOW_SECONDS = 7 * 24 * 3600


def group_chat_snapshot_fields() -> dict[str, str]:
    """Bucketed group chat counts for this profile's snapshot; ``{}`` when a store cannot be read
    (the snapshot then keeps its pre-group-chat shape)."""
    try:
        from gateway.hosted_rooms import default_db_path
        from hermes_constants import get_hermes_home
        from persistence_assembly import open_group_activity_reader

        from .shared_metrics_contract import size_bucket

        home = get_hermes_home()
        since = time.time() - _WINDOW_SECONDS
        rooms = dict(open_group_activity_reader(home / "state.db").read(since=since).rooms)
        standalone = default_db_path()
        if standalone.parent == home:  # the root profile also counts the standalone backend's
            # An upgraded install holds old rooms in both stores; the standalone copy (live, disbanded,
            # or pruned to a retired id) wins until the gateway takes it over (and fences it), so each
            # group chat is counted once.
            activity = open_group_activity_reader(standalone).read(since=since)
            rooms.update(activity.rooms)
            for room_id in activity.retired_ids:
                rooms.pop(room_id, None)
        live = [room for room in rooms.values() if not room.disbanded]
        counts = (
            len(live),
            sum(room.active_since for room in live),
            sum(room.created_since for room in live),
            sum(room.has_peer for room in live),
        )
        return {field: size_bucket(n) for field, n in zip(GROUP_CHAT_SNAPSHOT_FIELDS, counts, strict=True)}
    except Exception:  # never cost the rest of the snapshot
        logger.debug("group chat counts unavailable for the install snapshot", exc_info=True)
        return {}
