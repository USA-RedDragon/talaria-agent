# One session id per chat

Status: decided (2026-12-01). No storage rewrite. Compaction always stays in place.

## Question

Talaria's hub, pins, cron links, leftovers and agent messages all key on a chat's session id. Upstream
Hermes can end a session on compaction and continue it under a new id (`parent_session_id`, `end_reason =
'compression'`). Should the fork move to one permanent id per chat, with compaction epochs inside the session,
an alias table and a migration that folds existing chains?

## Finding

That is already how the store behaves, and production has no chains to fold.

- `compression.in_place` defaults to `true` in upstream v0.23.1 and v0.23.5. In-place compaction
  (`archive_and_compact`) soft-archives the summarized rows under the same id (`active = 0, compacted = 1`,
  still searchable) and inserts the new window as active rows. Model, title, pin, origin, device binding, todos
  and the ledger stay on the row. The codex runtime's server-side compaction keeps the id too.
- Rewind is in place as well: rows are flagged and `sessions.rewind_count` goes up. No new id.
- Resume, adoption and `delegate_task action='continue'` reuse the stored id.
- Both production stores (schema v33, 2026-12-01): no session has `end_reason = 'compression'`. Hermes
  compacted 212 chats in place in the week before. The only `parent_session_id` edges are subagents
  (`_delegate_from`) and deliberate branches (`_branched_from`). Both are separate chats by design.

Only `compression.in_place: false` rotates ids. Nobody sets it.

## Decision

- The fork refuses `compression.in_place: false`. `agent.compaction_settings.compaction_in_place()` always
  returns `true` and logs the refusal once. Agent init and the gateway's `session.mutate compress` both read
  it. The rotating code path stays in the tree as upstream's (it is still reachable through the
  `in_place=False` arguments that upstream's tests pass directly), but no configuration selects it.
- No alias table and no migration: there are no chains to fold. A store that does hold old chains keeps
  reading them through upstream's lineage walks (`tip`, `resume_lineage_ids`).
- The hub symptoms that looked like id swaps (a false "N messages rewound" divider, the view jumping on
  compaction) were hub-side handling of in-place compaction snapshots. They are fixed in the hub
  (talaria 6a79ab10, hub v0.26.154).

Upstream candidate: making in-place the only mode, and later deleting the rotation path.
