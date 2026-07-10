<!-- markdownlint-disable MD024 -->

# Changelog

## 0.0.1

- Initial Lightning AI sandbox integration for Deep Agents.
- `LightningSandbox` adapts an existing `lightning_sdk.sandbox` sandbox to the
  Deep Agents sandbox backend protocol (`execute`, `upload_files`,
  `download_files`).
- Added a Deep Agents Code sandbox provider entry point so `dcode --sandbox
  lightning` works after installing `langchain-lightning` into the `dcode`
  environment.
