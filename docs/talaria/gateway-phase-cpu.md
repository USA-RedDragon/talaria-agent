# Gateway phase CPU

Every 300 seconds the gateway logs the ten phases with the most CPU in that
window. The `phase cpu` line reports CPU milliseconds and completed span counts.
A read-only collector can also read `$HERMES_HOME/logs/phase-cpu.json`. It is
replaced atomically and contains the latest `window` and process `lifetime`
totals. Use `generated_at` to detect a stale file after startup or restart.
Lifetime counters reset in the successor; a released carrier may still log its
own CPU but does not publish the shared file.

`dispatch.window` and `dispatch.lifetime` break down the corresponding
`tool.dispatch` totals by fixed tool name (`tool.dispatch.terminal`, etc.).
Unknown and dynamic names share `tool.dispatch.other`. The main tables already
include this work; do not add the breakdown to them. The `dispatch cpu` INFO
line lists the busiest dispatch buckets in a nonempty window.

`transcript.window` and `transcript.lifetime` count successful stored reads by
`latest`, `older` (latest with cursor), `oldest` (initial), `forward` (oldest
with cursor), or `subagent`. Divide `worker_cpu_ns` by `reads` for CPU per RPC,
not by `jobs`: the charging executor can run multiple jobs for one read.
These details post on read completion, not at each individual
`gateway.rpc.session.transcript.worker` span exit. Do not add them to that phase.
Each read records `hit` or a `miss_*` reason; `miss_window_shifted` means a
different cursor, including the first walk. `miss_evicted` uses the last 512
capacity evictions. `rows_encoded` counts result rows serialized, `rows_out`
counts returned rows, and `bytes_out` counts UTF-8 result bytes before the RPC
envelope. Exclusive thread-clock slices (`*_cpu_ns`) cover `sql` (indexed page,
revision, handoff and call lookups), `decode` (row materialization and cache
reads), `projection`, `redaction` (including commentary), `encode` (including
fit checks), and `compression` (cache packing and unpacking). Routing, other
store work and bookkeeping can leave a residual. Absent counters are zero.

A frame miss can still reuse `rows_reused` rows. A pinned single-segment latest
walk keeps movable row fragments within the existing page budget, packing large
pages together and tracking handoff slots separately from their carrier. After up
to 64 appends the pager verifies the store revisions, new IDs and slots, the old
boundary group and the display policy, then refits the requested page with its
normal tool groups and byte limit. Older cursors at or below the proven old edge
can continue a walk as new rows arrive; they do not advance the edge.
`rows_encoded` counts newly serialized output rows, not the boundary check. The
full result still has to be materialized for the caller. Rotations, unpaired tool
results and unproven changes fall back to the regular pager.

`requested_rows` sums limits. The `shift_*` fields count observations, not
exclusive miss reasons. `cold`, `scope`, `evicted`, `lineage` and `bypass`
describe availability. `unverified`, `rewrite`, `nonappend`, `append` and
`midwalk` describe storage checks; `growth_rows` sums observed growth, which
can repeat across older cursors. `gap` means no link at this cursor;
`available_rows` includes lookahead and hidden slots. `boundary` and `policy`
flag failed replay checks. `normalized`, `handoffs` and `unmovable` describe
loaded windows. A handoff does not preclude `saved` (publication before trimming).

`gateway.worker.<group>.unscoped` measures CPU outside root scopes on worker threads
that entered instrumentation, including startup before their first scope and the tail
at thread retirement. It reuses the boundary clocks. Counts are gaps, not jobs;
wall time is zero. A live worker's unfinished gap posts at the next root scope
or exit. Loop checkpoints take over from this accounting on loop threads. Neither
threads that never enter instrumentation nor CPU in still-open spans are inferred
from process CPU. `gateway.background.log_record` covers all file handlers per
queued record; `gateway.background.token_batch` covers one claimed usage batch,
including retries as separate attempts.

Each row contains `cpu_ns`, `wall_ns`, and `count`. CPU is measured on the thread
executing the work and is exclusive of nested measured spans. Completed spans
are counted in the window when they close; a long phase can therefore charge
CPU to a later window. Divide a window's `cpu_ns` by `window_s` and by 1,000,000
for mCPU. Wall time is scope duration less measured synchronous child spans;
async RPC wall time includes suspension, but its CPU excludes work done by other
tasks while suspended. Wall times can overlap across threads and requests and
are not process elapsed time. Counts describe the measured boundary, not always
one model round, tool invocation, or incoming request.

| Phase | Work charged |
| --- | --- |
| `model.request_assembly` | History and request preparation, pressure/tip lookups, schemas, cache markers, and fingerprints |
| `provider.send.*`, `provider.receive.*` | Separate SDK request-open and response-stream envelopes for `openai_codex`, `claude_pool`, and `claude_directsdk` |
| `model.post`, `turn.post.*`, `turn.other` | Response checks and tool-round bookkeeping; persistence, usage, finalization, hub projection, created paths, and decision ledger; remaining synchronous turn work |
| `tool.round`, `tool.middleware`, `tool.dispatch`, `tool.programmatic_dispatch`, `device.exec` | Tool scheduling, middleware, authorized dispatch, programmatic tool calls, and gateway-side execute calls into the device backend |
| `gateway.rpc.*` | Known Hub methods, including separate worker and reply charges where applicable; unrecognized methods share a fixed bucket |
| `gateway.background.*`, `gateway.cron.*` | Leftovers, disk footprint, change watcher, and cron listing work |
| `compression.*`, `gateway.restart_carry*` | Compression gates and work, and turn restart/carry work |

The Codex send span covers SDK serialization, transport upload, and opening the
response (including headers); receive covers body iteration and decoding. For
Claude adapters that start the actual work lazily, the first pull can include
transport startup; buffered calls cannot expose an internal send/receive split.
`device.exec` covers the backend call in this process, including a local fallback
if selected by the device router. The counters do not measure remote devices,
child processes (including Claude CLI), or uninstrumented work, and they never
record requests, messages, tool arguments, or identifiers.

Run `python -m scripts.bench_phase_cpu` on one pinned CPU to reproduce the warm
boundary microbenchmark. The output separates full scope thread-CPU cost from
entry and exit wall-clock quantiles, with empty controls subtracted.
