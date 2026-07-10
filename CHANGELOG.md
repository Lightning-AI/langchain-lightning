<!-- markdownlint-disable MD024 -->

# Changelog

## Unreleased

- Default new sandboxes to the `python313` runtime so Deep Agents file tools
  (`python3 -c` helpers) work without post-boot package installs.
- Resume paused/stopped persistent sandboxes when reconnecting by id
  (`resume_if_needed` + provider `get_or_create`).
- Ensure the configured workdir exists via shell `mkdir -p` (`ensure_workdir`).
- Provider create options: `persistent`, `network_policy`, `image` (mutually
  exclusive with `runtime`).
- Enforce per-command timeouts with GNU `timeout` on the sync run path.
- Expose `get_work_dir()` / `.sandbox` on `LightningSandbox` for host integrations.
- Document env vars and reconnect flow in the README.

## 0.0.1

- Initial Lightning AI sandbox integration for Deep Agents.
- `LightningSandbox` adapts an existing `lightning_sdk.sandbox` sandbox to the
  Deep Agents sandbox backend protocol (`execute`, `upload_files`,
  `download_files`).
- Added a Deep Agents Code sandbox provider entry point so `dcode --sandbox
  lightning` works after installing `langchain-lightning` into the `dcode`
  environment.
