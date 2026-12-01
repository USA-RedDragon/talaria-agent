# Runbook: moving production from talaria-hermes v0.23.1-pN to talaria-agent

Scope: the two Hermes instances in home-cluster-flux, `hermes-kittykat` (Katelyn) first, then `hermes`
(Jacob). Today both run `ghcr.io/usa-reddragon/talaria-hermes:v0.23.1-p14x`, which is upstream v0.23.1 plus
talaria's `hermes/patches`. Afterwards they run the image this repository releases, on the same image name. The first release:

- `ghcr.io/usa-reddragon/talaria-hermes:v0.23.5-t1@sha256:5ee6f145a9b784ea893b0de3af99727d352f3df7ce10ed8cef2e2dbfba59861b`
  (multi-platform index, amd64 and arm64; git tag `v0.23.5-t1` = `bba8cf0ecd`, Release run 46754293505 with
  CI green). Through the cluster's mirror: `jacob.pub/ghcr.io/usa-reddragon/talaria-hermes`.

## What changes in state.db

Dry run on copies of both stores (2026-12-01, talaria-agent `a0285ae4f3`):

| | hermes-kittykat | hermes |
|---|---|---|
| size | 44 MB | 4.06 GB |
| schema_version before / after | 33 / 33 | 33 / 33 |
| sessions / pinned / titled | 77 / 0 / 73 | 2452 / 1 / 2418 |
| subagent children (`parent_session_id`) | 31 | 1850 |
| sessions ended by compression (id chains) | 0 | 0 |
| chats compacted in place | 1 | 1214 |
| messages (active, compaction archive) | 4714 (4706, 8) | 629442 (478838, 137305) |
| schema change on first writable open | table `resumable_subagents`, column `sessions.prompt_cache_clock` | same |
| row counts before = after | yes | yes |
| `PRAGMA quick_check` before and after | ok | ok |
| drift probe after open | none | none |
| reads through the new storage interface (25 newest chats + pinned) | 25 ok, ids unchanged | 25 ok, pin read back |
| open time | 0.06 s | 0.07 s |
| errors | none | none |

- The change is additive: the gateway's first writable open runs the declarative `SCHEMA_SQL` and the column
  reconcile. Nothing is rewritten and the schema version stays 33.
- No id migration and no fold step: neither store holds a compression chain. Chats keep their ids, and
  compaction stays in place (`compression.in_place: false` is refused; see `docs/design/stable-chat-id.md`).
- Rollback check: the v0.23.1 fork code (`fork-base/v0.23.1`) opened the migrated copy, listed sessions,
  read the pin back, and wrote a session and a message. The extra table and column are ignored.

## Before the switch

1. Clear the blockers below. In particular, the talaria plugins must run on the new image.
2. Use `v0.23.5-t1` above, or a newer `v0.23.5-tN` whose Release run is green.
3. Run the image against a copy of Katelyn's home once, off-cluster: `talaria-agent gateway run` on a copied
   `/opt/data/hermes`. Check that the plugins load (`plugins list`) and that one chat resumes.
4. Take a fresh backup: run the instance's restic backup on demand (`apps/<app>/resources/restic`), and also
   save `state.db` and its WAL with the read-only copy (`sqlite3 ... ".backup"` from inside the pod, onto the
   volume).

## Switch (one instance at a time, Katelyn's first)

1. In a fresh temporary worktree of home-cluster-flux, change `apps/hermes-kittykat/resources/app/values.yaml`:
   - `hermesTag` → `v0.23.5-t1@sha256:5ee6f145a9b784ea893b0de3af99727d352f3df7ce10ed8cef2e2dbfba59861b` (the anchor feeds the gateway, the init containers and
     `HERMES_IMAGE_TAG`);
   - `HERMES_BASE_IMAGE` → `docker.io/nousresearch/hermes-agent:v0.23.5@sha256:...`;
   - leave every other key alone. The `hermes` command, `/opt/hermes/.venv` and `HERMES_HOME` keep their
     names in the new image.
2. Commit and push. The rollout is zero downtime (Jacob, 2026-11-24): turns carry across the restart, so don't
   wait for them to drain. `hx-allroll-carry.sh` cannot do this one yet, because its tag pattern is
   `v0.23.1-pN` (blocker 4).
3. Watch the new pod: readiness from the hub (`/health` on :9120), the gateway log for `DeclarativeDrift`,
   plugin load errors and `in_place=false is refused`, then one turn in an existing chat and in a new chat,
   a compaction (`/compress`), a subagent, and a cron run.
4. Check the store from the pod: row counts match the backup, `schema_version` is 33,
   `resumable_subagents` exists, and pinned chats are unchanged.
5. Wait a day on Katelyn's instance, then do the same for `apps/hermes`.

## Rollback

- Pin `hermesTag` and `HERMES_BASE_IMAGE` back to the previous `v0.23.1-pN` digests and roll. The v0.23.1 code
  reads and writes the migrated store (checked on the copy). The new table and column stay; they are harmless.
- If the store itself is damaged (quick_check not ok, drift the gateway cannot repair), stop the pod (scale to
  0), restore `state.db` from the saved copy or from restic, and start the old image.
- Rows written by the new image that only it understands (`resumable_subagents` records) are ignored by the
  old one. Subagents that were waiting at the switch-back resume through the old handoff path.

## Blockers

1. (Cleared 2026-12-01) Image publishing and upstream-sync secrets: write access on the package is granted,
   `AUTO_COMMIT_APP_ID`/`AUTO_COMMIT_APP_KEY` are set, and `v0.23.5-t1` is published.
2. Talaria plugins use the removed `SessionDB` internals. v0.23.5 keeps `hermes_state` only as a compatibility
   module with the public names, so these break:
   - `plugins/subagent-routes/routes.py` (`SessionDB(read_only=True)`, `_is_compression_child_row`);
   - `plugin/device/insights.py` (`_read_ctx`, `_decode_content`, `get_compression_tip`,
     `get_compression_lineage`).

   Both need porting to the storage interface (`persistence_assembly.open_persistence_reader`,
   `reader.lineage`, `reader.messages`) before the switch. `talaria-private-plugins` (claude-accounts,
   claude-subscription-directsdk, project-memory and others) needs the same check; it was not reviewed here.
3. Rollout tooling. `~/.cache/hx-allroll-carry.sh` matches only `v0.23.1-pN` tags, so it needs a
   `v0.23.5-tN` pattern before it can carry the new image.
4. The talaria repository's `hermes/` build (Dockerfile, `apply-patches.sh`, the patch table) stays the
   production source until the switch. Patches landed there after 0216 must be ported here first.
