# Contributing to TitanInfra

Thank you for improving TitanInfra.

## Development workflow

1. Fork the repository and create a focused branch.
2. Follow the [English development guide](docs/en/development.md) or [中文开发指南](docs/zh-CN/development.md) to install the pinned TorchTitan runtime and test dependencies.
3. Keep public API, recipes, and both documentation languages synchronized.
4. Add or update behavioral tests for every code change. Do not weaken tests to accommodate a regression.
5. Run `git diff --check`, the relevant pytest suites, package build, and Markdown-link checks before opening a pull request.
6. Explain the motivation, user-visible behavior, validation evidence, and any remaining hardware/model limitations in the pull request.

## Architecture review

Use the [TitanInfra architecture review](.agent/titaninfra-architecture-review/README.md) for changes that cross data, model, training, or recovery responsibilities. Maintain its policy and validation examples in this repository.

## Documentation and compatibility

- `README.md` is English; `README.zh-CN.md` is its Chinese counterpart.
- Every guide in `docs/en/` has a same-named guide in `docs/zh-CN/`.
- Use neutral paths such as `/data/...` and `/models/...`; never commit private endpoints, local credentials, generated checkpoints, datasets, or personal agent settings.
- Write source comments, Python docstrings and Pydantic field descriptions in English. This includes shell scripts, Dockerfiles and configuration files. Keep the same wording in the development and public trees. Preserve translated guides and multilingual examples.
- TitanInfra publicly supports Pretrain, SFT, CPT, and RL. Use `titaninfra.rl` for RL.
- Preserve BSD 3-Clause and applicable third-party notices in derived files.

## Questions

Use [GitHub Issues](https://github.com/zzhaobh/titaninfra/issues) for bug reports, feature proposals, and compatibility questions. Include a minimal reproduction and the exact Python, PyTorch, TorchTitan, and TitanInfra revisions.
