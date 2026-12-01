# Talaria Agent and Hermes Agent

Why Talaria builds on Hermes Agent, and why it is a fork: <https://usa-reddragon.github.io/talaria/about/why-hermes.html>

## How to sync

`main` is upstream's newest tag we track (named in `.github/upstream.txt`) with the Talaria commits on top, one commit per change. Each commit that came from the old patch series ends with a `Talaria-Patch: <number>-<name>` trailer, so `git log --grep "Talaria-Patch: 0042"` finds it.

The `Upstream sync` workflow (`.github/workflows/upstream-sync.yaml`) runs daily. When upstream has a newer stable tag (`vX.Y.Z`) it rebases the Talaria commits onto it and opens a pull request from `sync/<tag>`. It needs the repository variable `AUTO_COMMIT_APP_ID` and the secret `AUTO_COMMIT_APP_KEY` (the `usa-reddragon-auto-commit` GitHub App). On a conflict it opens an issue instead.

By hand:

```sh
git remote add upstream https://github.com/NousResearch/hermes-agent   # once
git config rerere.enabled true                                          # remembers conflict fixes
git fetch upstream --no-tags "+refs/tags/vNEW:refs/tags/vNEW" "+refs/tags/vOLD:refs/tags/vOLD"
git switch -c sync/vNEW main
git rebase --onto vNEW vOLD
```

Fix each conflict, `git add`, `git rebase --continue`. Where upstream changed a file this fork deleted (its own CI workflows, the translated READMEs), delete it again. Then set `.github/upstream.txt` to `vNEW`, run the checks, and push the branch.

Decisions made while porting onto a new release are written down in the commit that made them.

### Landing a sync

A rebase gives every Talaria commit a new hash, so `main` cannot be merged with the pull request button: land it by moving `main` to the branch once CI is green:

```sh
git push --force-with-lease=main:<old main sha> origin sync/vNEW:main
```

That is the one place `main` is rewritten. The push starts the `Release` workflow, which builds the image as `v<upstream>-t1` of the new release.

## Rebrand

The product name, command and links come from `PRODUCT_NAME`, `PRODUCT_CLI`, `PRODUCT_ID` and `PRODUCT_URL` in `hermes_constants.py`. Names that other software depends on keep their Hermes names: `HERMES_*` environment variables, `hermes_*` Python modules, the data directory (`~/.hermes`, `/opt/data/hermes`), the `hermes-agent` distribution name and plugin entry points, wire ids (`hermes-gateway-v1`, `X-Hermes-*`, `hermes.*` methods). The `hermes` command stays as an alias of `talaria-agent`, and the API model id `hermes-agent` is accepted as an alias of `talaria-agent`.

## Commits that could go upstream

These changes are generic fixes or opt-in features without Talaria-specific names, so upstream could plausibly accept them. They come from the port triage of the first 175 changes; later ones (`0179` onward) were not triaged. A patch marked "partly covered" has a part that upstream already provides.

- `0001-compression-main-model-routes`: feat(compression): summarise listed or larger-window chats on their own main model
- `0002-terminal-auto-background`: feat(terminal): move long foreground commands to the background
- `0003-image-render-confinement`: security.image_render_paths confines image.render reads
- `0004-session-list-scope`: feat(gateway): scope session.list to an audience judged by plugins
- `0005-plugin-agent-state-api`: feat(plugins): agent_turn_start/end hooks and a running-subagent snapshot
- `0006-ollama-num-ctx-scope` (partly covered by upstream): scope model.ollama_num_ctx to self-hosted routes
- `0008-acp-session-list`: configurable session sources for session/list
- `0009-acp-load-running`: attach to a running session loaded from another folder
- `0012-background-process-handoff`: feat(process): hand background processes to the next gateway
- `0013-tool-search-eager`: feat(tool-search): tools.tool_search.eager keeps named tools and toolsets direct
- `0014-adopted-command-markers`: fix(terminal): strip wrapper markers from a command moved to the background
- `0015-compaction-keep-last-skill`: feat(compression): keep the newest skill across compaction
- `0018-steer-controls-after-restart`: fix(gateway): a surface's chat keeps its steer controls after a restart
- `0019-steer-current-turn`: a steer lands only in the current turn
- `0020-skill-config-managed-overlay`: skill config reads take the managed overlay
- `0021-subagent-controls-listed-children`: fix(gateway): stop, steer and tail reach every child the dock lists
- `0022-stale-breaker-ends-call`: a stale kill that opens the breaker ends the call
- `0023-subagent-provider-patience`: feat(delegation): optional subagent patience with an unresponsive provider
- `0024-session-background-tool`: feat(gateway): session.background_tool moves a running terminal command to the background
- `0025-delegation-route-report`: fix(delegation): name each subagent's route in results and notices
- `0026-mid-turn-subagent-results`: feat(gateway): opt-in subagent results that reach a running turn
- `0027-delegation-keep-child-processes`: feat(delegation): keep a subagent's background processes for its parent
- `0028-sandbox-background-tree-kill`: fix(process): a sandbox background kill stops the command too
- `0029-adapter-settle-push-only`: fix(gateway): settle before lifecycle sends only for adapters that push
- `0032-standby-takeover-log`: fix(gateway): log a standby's takeover in gateway.log
- `0034-config-parse-once`: perf(config): parse an unchanged config.yaml once for read_config_doc
- `0035-listener-start-hold`: feat(gateway): hold requests to a starting gateway until it is ready
- `0041-restart-reads-grace`: feat(gateway): a long poll no longer holds a restart stop
- `0042-subagent-reply-to-parent`: feat(delegation): tell a subagent how to answer its parent mid-run
- `0045-newest-pick-supersedes`: feat(gateway): a newer model pick supersedes the stored pick
- `0046-reclaim-orphaned-turn-lease`: feat(sessions): reclaim a turn lease its own process orphaned
- `0047-restart-wait-ws-reads`: feat(gateway): a restart wait answers a front end's read-only socket verbs
- `0049-container-boot-one-shot`: fix(container): only the default or gateway command boots gateways from run intent
- `0050-list-retired-open-chat`: fix(gateway): list an open local chat that left memory
- `0051-no-model-configured`: fix(gateway): refuse session.create with no model plainly
- `0052-docker-build-only-tools`: a docker image does not report pnpm as out of sync
- `0054-ollama-served-context`: detect the context window Ollama serves
- `0056-replay-buffer-events`: feat(gateway): gateway.replay_buffer_events bounds the replay ring
- `0059-ws-chat-lanes` (partly covered by upstream): fix(tui-gateway): a chat's slow request no longer holds the rest of its socket
- `0060-web-autodetect-client-side-only`: autodetect never picks a server-side-only search provider
- `0061-vision-fit-resize` (partly covered by upstream): feat(vision): fit resize mode, image size keys
- `0066-web-extract-keyless-default` (partly covered by upstream): web_extract always has a keyless provider
- `0067-execute-code-remote-cwd`: fix(execute_code): remote probes run in the environment cwd
- `0068-compaction-user-provenance`: fix(compression): one classifier for the user's words
- `0071-prune-keeps-last-skill`: fix(compression): proactive prune spares the skill compaction keeps
- `0073-ollama-served-window-everywhere`: Ollama's served window on any host and at runtime
- `0074-goal-resume-after-restart`: an active goal resumes after a gateway restart
- `0076-skill-create-overlap`: feat(skills): skill_manage create asks to extend an overlapping skill
- `0078-decision-ledger`: feat(compression): decision ledger kept outside the summary
- `0079-structured-summary`: feat(compression): structured summary in Claude Code's layout
- `0082-always-approval-keeps-managed-config`: an always approval keeps the managed settings in config.yaml
- `0083-session-trash`: feat(sessions): a delete moves the chat to a trash for 7 days
- `0085-nous-aux-only-when-signed-in`: fix(auxiliary): the auto chains try Nous Portal only when signed in
- `0089-goal-no-turn-cap`: no turn budget by default, pause only when stuck
- `0091-plugin-section-max-chars`: feat(plugins): a plugin prompt section can be larger than 4,000 chars
- `0092-subagent-wait-on-process`: feat(delegate): a subagent can end its turn waiting on a background job
- `0093-gateway-stall-watchdog` (partly covered by upstream): feat(gateway): record all thread stacks when the event loop stalls
- `0094-project-skills`: feat(skills): project skills and global skills
- `0096-subagent-last-preview`: fix(delegate): subagent.list says what the last tool was given
- `0098-keep-queued-messages-on-failed-turns`: a failed or interrupted turn keeps the user's queued message
- `0099-provider-user-line`: a provider's own line for the user ends the turn as is
- `0103-cron-result-wakes-chat`: a cron result delivered into a chat starts a turn there
- `0104-subagent-prompt-without-live-session`: fix(delegate): a subagent's question outlives its chat's memory; a child's error names its exception
- `0106-approval-denial-ask-user` (partly covered by upstream): fix(approval): a refused approval tells the agent not to work around it and to ask the user
- `0110-subagent-brief`: feat(delegate): subagent.list and session.transcript give a subagent's whole goal and context
- `0112-subagent-answer-keeps-chat-question`: fix(gateway): a subagent's answer no longer withdraws the chat's open question
- `0117-quiet-end-on-wake`: an empty reply to a wake or after agent_send ends the turn quietly
- `0118-quiet-end-after-background-launch`: a quiet end also follows a background delegate_task
- `0119-execute-code-reach`: fix(execute_code): name what the code can call, so no stub runs
- `0122-execute-code-not-scratchpad`: fix(execute_code): say it is not a scratchpad for text or a no-op
- `0123-searxng-failed-engines`: SearXNG search fails when its engines failed and nothing came back
- `0124-session-search-recall`: fix(session_search): find the chat's finished subagents and match long queries
- `0127-subagent-job-watch`: fix(delegate): a chat message never stops its subagents' waits
- `0132-background-run-time`: feat(process): a background command's start and end times reach the hub
- `0140-session-search-position`: fix(session_search): say where a read or scroll sits in the chat
- `0143-context-compacts-notice`: tell agents their context compacts on its own and how full it is
- `0145-cron-run-own-approval-key`: a run uses its own approval session key
- `0146-cron-notice-own-output`: a manual run's notice shows only the output that run saved
- `0158-seen-images`: feat(display): keep a copy of every image the model saw
- `0159-seen-images-every-path`: keep a copy of the images an auxiliary vision model or a text-mode attachment showed
- `0160-stall-watchdog-unique-report-names`: fix(gateway): two stall reports in one second are two files
- `0165-command-run-time`: feat(terminal): every command result says how long it ran
- `0167-compaction-restore-files-skills`: feat(compaction): restore recent files and every loaded skill
- `0174-skill-invocation-text`: keep a skill turn's body in skill_text on transcript rows
- `0176-approval-revoke-listeners`: session approvals tell listeners when they end
- `0177-no-dead-waits-before-commands`: no dead waits before a command runs
- `0178-subagent-cwd-own-record`: a subagent's terminal cwd stays its own
- `compaction: refuse compression.in_place=false` (not a patch, fork commit): every chat keeps one session id; compaction never rotates it. See `docs/design/stable-chat-id.md`
