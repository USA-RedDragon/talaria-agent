# Gateway identity, config and secrets without a shared data home

These are opt-in deployment seams. They do not replace gateway ownership, session state, or existing local credential consumers. A stock CLI or gateway still reads `config.yaml` and `.env` from its Hermes home, generates `install_id` there, and uses the existing provider login workflows.

## Identity

- Set `HERMES_INSTALL_ID` to the existing 32-character lowercase hexadecimal installation ID, identical across replicas. Set it from deployment configuration, not a pod or hostname field. An invalid explicit value fails rather than minting a second installation ID.
- Set `HERMES_PROFILE_NAME` to the logical launch profile (`default` for an ordinary root gateway). A request routed into a profile scope uses that scope, not the launch pin. Existing named profiles still need to be provisioned and discoverable.
- Set `HERMES_POD_UID` with Downward API `fieldRef.fieldPath: metadata.uid`. `pod_identity()` returns the pod UID (hostname on standalone installs) and a process epoch that changes across container restarts. Use the pair to identify a claimant; it does **not** replace the authority store's monotonic fencing generation.

## Configuration

Mount `config.yaml` read-only under `/etc/hermes` (or set `HERMES_MANAGED_DIR`). The administrator layer protects matching settings and wins over the runtime layer. Do not seed or rewrite the ConfigMap from a running replica. Store references, not credential values, in ConfigMaps.

Set `HERMES_CONFIG_BACKEND=overrides` to select the CAS-backed user layer. `HERMES_RUNTIME_OVERRIDES_DRIVER=filesystem` is its default; set `HERMES_RUNTIME_OVERRIDES_DIR` to a dedicated absolute path. The directory is per **installation**; the store keeps one private versioned `<profile>.json` record per logical profile. Use `RuntimeOverrideStore.read` and `compare_and_set`, or use existing config APIs to resolve managed and user layers. Writers receiving `override_conflict` must re-read and reapply their intended mutation, not overwrite using a new revision. Do not manually edit the revision envelope. Legacy `config.yaml` is not migrated automatically. On separate filesystems replicas have independent revisions; shared production overrides need a Postgres driver and an import of the user layer before cutover.

## Fixed secrets

Use `secrets.mounted.env_map` or `secrets.env.env_map` under the managed config's `secrets` section, with `enabled: true` for each driver in use. The map keys are destination environment names; values are bare Secret keys or source environment names. Example (no secret values):

```yaml
secrets:
  mounted:
    enabled: true
    env_map:
      EXAMPLE_API_KEY: example-key
```

Set launch-only `HERMES_SECRET_FILES_DIR` and mount a separate read-only Kubernetes Secret projection at `<dir>/<profile>` per served profile. Keep the entire projection (including Kubernetes' `..data` link) inside that mount; individual `subPath` mounts do not receive updates. A file's contents are used as-is. Filenames are single keys, not paths, and links resolving outside the profile's projection are refused. The env source sees only the existing scoped source environment and does not make unrelated launch credentials visible to a routed profile. Fixed secret hydration follows the existing startup/profile snapshot and reload behavior; projection changes do not imply immediate in-process reload.

## Rotating Claude OAuth slots

`open_rotating_credentials()` selects the filesystem driver by default. Set `HERMES_ROTATING_CREDENTIALS_DIR` to override `<process home>/runtime/rotating-credentials`. Use a private, installation-specific store: it contains credential bytes, not encrypted by the filesystem driver. The filesystem driver coordinates only writers using the same filesystem and locking semantics.

Provision only newly obtained grants, then use `rotate_claude_oauth_slot(source, slot, version)` to refresh the Claude `.credentials.json` record without materializing it in a CLI directory. Both `claude/` and `claude-code/` consumers of the **same grant** must resolve to the **same** `CredentialSlot(provider, account)`. The driver holds a per-slot OS lock during the exchange, publishes a durable `(pod ID, epoch, version)` fence first, and publishes the replacement only after checking that fence. A conflicting replica cannot exchange the old grant. An ambiguous exchange fails closed: no automatic timeout or takeover makes the old grant readable again. Re-authenticate and provision the fresh grant using the quarantined record's current version. Never copy a shared grant into multiple slots or back into an independent CLI writer.

This does not change the legacy Claude Code borrowing and pool paths. Cutover requires integration in the private `claude-accounts`/DirectSDK plugin and a review of all external Claude CLI writers, then import into one shared credential broker with scoped grants and restart/overlap validation. Kubernetes projected Secret files are read-only and must not act as a mutable OAuth broker. Do not put rotating records in the generic config database or blob store.
