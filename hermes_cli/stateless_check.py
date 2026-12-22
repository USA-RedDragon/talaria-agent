"""Report known gateway write locations without starting the gateway."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from hermes_constants import (
    SCRATCH_CACHE_ENV, get_configured_hermes_scratch_root, get_default_hermes_root,
    get_hermes_home, get_hermes_scratch_root,
)


_HOME_TARGETS = {
    "config and credentials": (
        "config.yaml", "config.yaml.lock", "SOUL.md", ".env", "install_id", ".install_id.lock",
        "auth.json", "auth.lock", "webapp", "log_hash_salt", "mcp-tokens", "vault",
    ),
    "local state backend": (
        "state.db", "state.db-wal", "state.db-shm", "state.db.fts_rebuild.lock", "state.db.quarantine.lock",
        "shared-state.db", "response_store.db", "runs_idempotency.db", "kanban.db", "projects.db",
        "verification_evidence.db", "sessions", "cron", "kanban", "memories", "project-memories",
        "created_paths", "decision-ledger", "pending", "pending_messages", "runtime/active_sessions.json",
        "runtime/bot_live_delivery", "channel_directory.json", "model-profiles.json", "model-profiles.lock",
        "cache/schema_columns.json",
        "subagent-routes", "processes.json", "processes.json.lock", "plugin-data", "device", "companion",
        "logs/process-results", "logs/process-output", "telemetry",
    ),
    "gateway discovery and handoff": (
        "gateway.lock", "gateway_state.json", "gateway-starts.log", "gateway.standby", "gateway", "state",
        ".turn-carry", ".turn-carry.lock", ".turn-handoff.last.json", ".turn-handoff.json",
        ".ws-ticket-handover.json", ".restart_notify.json", ".clean_shutdown",
        ".gateway-planned-stop.json", ".gateway-planned-stop.json.accepted",
    ),
    "local artifacts and staging": (
        "seen_images", "attachments", "composer-pastes", "skills", "images", "workspace", "scripts", "hooks",
        "cache/spillover", "cache/terminal-output", "cache/generated", "cache/pages", "cache/delegation",
        "cache/images", "cache/audio", "cache/videos", "cache/documents", "cache/screenshots",
        "image_cache", "audio_cache", "video_cache", "document_cache", "browser_screenshots",
        "hosted-room-attachments", "session-exports", "skill-bundles", "cron/output", "hook_outputs",
    ),
    "optional adapters and operator operations": (
        "plugins", "platforms", "pairing", "logs/update_receipts", "logs/curator", "logs/dashboard-auth.log",
        "pastes", "backups", "browser-profile", "checkpoints", ".curator_backups", "mcp-installs", ".sync.lock",
    ),
}

_SCRATCH_TARGETS = (
    "cache", "cache/scratch", "cache/browser", "cache/browser-use", "cache/gateway_warm_modules.json",
    "cache/listing-verdicts.json", "cache/model_catalog.json", "cache/mcp_schema_cache.json", "cache/plugin_toolset_keys.json",
    "cache/nous_recommended_cache.json", "cache/openrouter_curated_catalog.json", "cache/reasoning_caps.json",
    "cache/platform-ca-bundle.pem", "cache/tool_discovery_cache.json", "disk_footprint", "approval_judge_qualification.json", "stop-trace",
    "logs/stalls", "models_dev_cache.json", "models_dev_cache.etag", "ollama_cloud_models_cache.json",
    "context_length_cache.yaml", "context_length_cache.yaml.lock", "provider_models_cache.json",
    "provider_models_cache.json.lock", ".skills_prompt_snapshot.json", ".codex_gpt55_autoraise_notice",
    "plugin-update-checks", "lsp", ".mcp-discovery.lock", "tui-theme-boot.json", "state",
)


def _dependency_targets() -> list[tuple[Path, str]]:
    from hermes_cli.runtime_state import install_lock_paths
    from pm.environments import _can_activate_baked, install_state_dir, named_install_state_dir, payload_venv

    if named_install_state_dir() is not None:
        return []
    project = Path(__file__).resolve().parent.parent
    state = install_state_dir(project)
    if not state.is_dir():
        return []
    generations = state / "environments"
    if payload_venv(project) is not None and _can_activate_baked(project, state) and not generations.is_dir():
        return []
    return [(path, "mutable dependency generations") for path in (
        *install_lock_paths(state), state / "publication.json", state / "leases", generations,
    )]


def _write_targets(home: Path, scratch: Path, log_target: str) -> list[tuple[Path, str]]:
    machine = get_default_hermes_root(home=home)
    scratch_machine = get_hermes_scratch_root(machine)
    targets = [(home / entry, group) for group, entries in _HOME_TARGETS.items() for entry in entries]
    targets.extend(_dependency_targets())
    targets.extend((scratch_machine / name, "local process rendezvous")
                   for name in ("spawn-ledger.json", "spawn-ledger.json.lock"))
    if os.name == "nt":
        targets.append((home / "gateway.pid", "Windows service rendezvous"))
    else:
        targets.extend((scratch / name, "local gateway rendezvous")
                       for name in ("gateway.pid", "gateway.sock", "gateway.sock.path"))
    xdg_state = os.environ.get("XDG_STATE_HOME", "")
    state_home = Path(xdg_state) if os.path.isabs(xdg_state) else Path.home() / ".local" / "state"
    locks = Path(os.environ.get("HERMES_GATEWAY_LOCK_DIR") or state_home / "hermes" / "gateway-locks")
    targets.append((locks, "gateway platform locks"))
    targets.extend((scratch / name, "rebuildable runtime data") for name in _SCRATCH_TARGETS)
    targets.extend((scratch_machine / name, "rebuildable dependency data")
                   for name in ("installs", "runtime/provider-plugins"))
    if log_target == "file":
        targets.extend((scratch / "logs" / name, "file logging") for name in (
            "agent.log", "errors.log", "gateway.log", "gateway-exit-diag.log", "gateway-shutdown-diag.log",
        ))
    for key, relative in SCRATCH_CACHE_ENV.items():
        raw = os.environ.get(key) or os.environ.get(key.upper())
        targets.append((Path(raw) if raw else scratch_machine / relative, f"tool cache ({key})"))
    targets += [(Path(raw) if (raw := os.environ.get(key)) else scratch / default, f"local staging ({key})")
                for key, default in (("TERMINAL_SANDBOX_DIR", "sandboxes"), ("BH_AGENT_WORKSPACE", "cache/browser-use/workspace"))]
    marker = os.environ.get("HERMES_SCRATCH_DIR", "")
    targets += [(Path(value), f"configured temporary files ({key})")
                for key in ("TMPDIR", "TMP", "TEMP") if (value := os.environ.get(key, "").strip()) and value != marker]
    return targets


def check() -> dict:
    home = get_hermes_home()
    scratch = get_hermes_scratch_root(home)
    configured = get_configured_hermes_scratch_root()
    mount = configured or scratch.absolute()
    errors = []
    if configured is None:
        errors.append("HERMES_SCRATCH_ROOT must explicitly name a disposable mount")
    try:
        resolved_mount = mount.resolve()
        if home.resolve().is_relative_to(resolved_mount):
            errors.append("HERMES_SCRATCH_ROOT must not contain HERMES_HOME")
    except (OSError, RuntimeError) as exc:
        errors.append(f"Cannot resolve HERMES_HOME or HERMES_SCRATCH_ROOT: {exc}")
        return {"scratch_root": str(mount), "errors": errors, "outside_scratch": []}
    if os.name != "nt" and len(os.fsencode(mount / "hermes-gw-0000000000000000" / "control.sock")) > 100:
        errors.append("Mount HERMES_SCRATCH_ROOT at a shorter path for the control socket")
    log_target = os.environ.get("HERMES_LOG_TARGET", "").strip().lower() or "file"
    if log_target not in {"file", "stdout-json", "stdout-text"}:
        errors.append("HERMES_LOG_TARGET must be file, stdout-json, or stdout-text")
        log_target = "file"
    outside = set()
    for path, group in _write_targets(home, scratch, log_target):
        try:
            actual = path.resolve()
        except (OSError, RuntimeError) as exc:
            errors.append(f"Cannot resolve write target {path}: {exc}")
            continue
        if not actual.is_relative_to(resolved_mount):
            outside.add((str(path), str(actual), group))
    return {
        "scratch_root": str(resolved_mount),
        "errors": errors,
        "outside_scratch": [{"path": actual, "configured_path": original, "writer": group}
                            for original, actual, group in sorted(outside)],
    }


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = check()
    print(json.dumps(report, indent=2))
    return int(bool(report["errors"] or report["outside_scratch"]))


if __name__ == "__main__":
    raise SystemExit(main())
