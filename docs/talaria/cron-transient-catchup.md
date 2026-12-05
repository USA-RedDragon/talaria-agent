# Cron catch-up for runs lost to usage limits and outages

A cron run that fails because of a Claude usage limit (session or weekly), a provider outage or an
internet outage is not the job's fault. It now runs once, as soon as the cause clears, so no
scheduled run is lost. Code: `cron/transient_catchup.py`; tests: `tests/cron/test_transient_catchup.py`.

## How these failures reach the cron runner

| Cause | What the runner sees |
|---|---|
| Every pool account at its limit (claude-pool) | The plugin raises `PoolExhausted` (429, `hermes_user_message`, `hermes_resets_at`); its classifier says `rate_limit`, not retryable. The turn ends with `failed: True`, `failure_reason: "rate_limit"`, `failure_resets_at`. |
| 429 / 402 usage window from the API | The agent's retries run out; the result has `failure_reason` `rate_limit` (or `billing` with `failure_resets_at`). |
| 5xx, 529 overloaded | After the agent's retry window: `failure_reason` `server_error` / `overloaded`. |
| Connection error, timeout | `failure_reason` `timeout`, or a raw `httpx.ConnectError` before the first call. |
| DNS failure | `socket.gaierror` (EAI_AGAIN / EAI_NONAME) in the cause chain of the provider resolve error or connect error. |
| Pool exhausted at agent start | `ProviderCredentialsExhaustedError` from agent init; the agent never ran. |

Before this change `_final_response_from_result` turned every failed result into a plain
`RuntimeError`, so the reason was lost. The run was booked `error`, a failure notice was sent, and
the job waited for its next regular tick. Two narrow special cases existed: `unreachable_retry`
(network failure with zero model calls, recurring jobs only, 5/15/30 min then give up) and
`quota_hold` (Codex `retry after Ns` only). One-shots were never retried.

## Design

- **Classification.** A failed agent result now raises `CronAgentFailure`, a `RuntimeError` that
  carries the result. `classify_failure` maps it to `usage_limit`, `provider_outage` or `network`.
  Anything else (the job's own error, a tool failure, a refusal, a bad config) is a real failure
  and is not retried.
- **One pending catch-up per job**, kept in `jobs.json` under `catch_up_pending`, so it survives a
  gateway restart. It records the first missed time, the newest missed time, the number of runs it
  covers, the reason, the provider, the reset time and any text already sent.
- **"As soon as able."** At the start of every tick, `service_pending` checks only the catch-ups
  whose `next_check_at` has come. It never calls a model:
  - usage limit: the provider's reset time (the first check waits for it), or the pool's own
    `primary_ready` (an account has room by its usage reading), or a successful model call on that
    provider by any chat (`agent/model_call_health.py`);
  - outage or network: a successful model call by any chat, or an HTTP GET to the provider's host
    (any answer below 500, 5 s timeout).
  A failed check moves `next_check_at` along 1, 2, 5, 10, then every 15 minutes. A cleared check
  makes the job due now. The due scan lets that one off-schedule instant fire.
- **No pile-up.** A regular tick that fails the same way joins the existing catch-up and adds 1 to
  its count. A regular tick that succeeds satisfies the catch-up. A catch-up run that fails
  transiently again goes back on the ladder. The run's prompt and its delivered result say that it
  is a catch-up for time T, why it is late, and how many runs it covers.
- **One-shots are retried.** The failed one-shot stays enabled, holds its fire until the catch-up
  is due, and gets its `claim_dispatch` slot back.
- **Partial runs.** When the failed attempt already sent messages (`send_message` tool calls), the
  catch-up's prompt lists them and says not to send them again. The delivered result says so too.
- **Give-up horizon.** A catch-up is dropped when its newest missed run is older than the job's
  period × `cron.retry_transient_horizon_periods` (default 2, at least 1 h, at most
  `cron.retry_transient_max_horizon_hours`, default 168), or `cron.retry_transient_oneshot_horizon_hours`
  (default 24) for one-shots. A dropped catch-up books a `missed` ledger row, leaves
  `catch_up_dropped` on the record and sends a failure notice.
- **Visibility.** The failure notice is held while a catch-up is pending. `cronjob list` (tool and
  `hermes cron list`) shows `catch_up_pending` (reason, scheduled time, runs covered, next check)
  and `catch_up_dropped`.
- **Default on.** `cron.retry_transient: true`; per job `retry_transient: false`
  (`--retry-transient off`, the tool's `retry_transient`, the web API). A job that opts out keeps
  the older `unreachable_retry` and `quota_hold` behaviour.

Runs that never started because no gateway was ready (headless tick) were already held without
being booked and fire at the next tick (`cron/scheduler_gateway_gate.py`); that is unchanged.
