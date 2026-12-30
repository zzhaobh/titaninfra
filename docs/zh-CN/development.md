# 开发与测试

[English](../en/development.md) · [README](../../README.zh-CN.md)

Grain 请使用[独立训练环境](../../README.zh-CN.md#elastic-grain)，再运行 `python -m pip install -e '.[dev]'` 和 `bash scripts/verify_install.sh`。开发依赖与 TorchTitan v0.5.0 均固定 `renderers==0.1.12`。完整 GPU 镜像使用不同运行时，仅固定 Grain 版本不能证明兼容。

## 环境

新建 Python 3.12 环境。此前 GPU 训练和恢复测试使用 PyTorch 2.15.0+cu132 和 Transformers 5.20.2。当前安装固定为 PyTorch 2.16.0 和 Transformers 5.25.1，训练和恢复需另行验证。仅在 Linux CUDA 13.2 上，若默认镜像缺少指定的 PyTorch 版本，请按 README 中的 `cu132` 命令先安装 PyTorch。不要通过隐式依赖解析替换固定的 TorchTitan 引擎。

```bash
git clone https://github.com/zzhaobh/titaninfra.git
cd titaninfra
git checkout main
# 先完成 README 的 Elastic Grain 安装。
python -m pip install -e '.[dev]'
bash scripts/verify_install.sh
```

如果只是运行 CPU 静态/release 检查，安装 `pytest` 的轻量虚拟环境即可。运行时测试需要上述完整依赖。

## 测试夹具

全量测试前下载 tokenizer 素材：

```bash
python tests/fixtures/tokenizers/download_all.py
```

这些文件是生成的测试输入，已被 Git 忽略。部分上游资源需要访问授权或可能不可用。FSB、MATH500、AIME/basic 和多轮测试所需的小型 fixture 已保存在 `tests/fixtures/datasets/`。

## CPU 测试

```bash
pytest tests/ -v -n auto -k "not roundtrip" \
    --ignore=tests/alignment \
    --basetemp=$TMPDIR/titaninfra-pytest
```

开发时可先运行聚焦测试：

```bash
pytest tests/test_public_snapshot.py tests/test_public_examples.py tests/test_kimi_vl_tutorial.py -v
pytest tests/test_basic.py tests/test_trainer.py tests/test_config.py -v
python -m py_compile examples/pretrain.py examples/sft.py
```

公开 example 测试只校验配置，不启动训练。Roundtrip、多 GPU、外部权重和部分 tokenizer 测试需要额外硬件、资源或网络，不能将它们表述为自包含的 CPU 覆盖。

## 静态与 release 检查

```bash
git diff --check
ruff check titaninfra/ tests/ scripts/ examples/
python -m build
bash scripts/verify_install.sh
```

`tests/test_public_snapshot.py` 检查必需文档、本地 Markdown 链接、内部目录清理、私有信息残留、BSD 元数据和原生 RL 公共接口（配置类型由 `titaninfra.config` 导出，`RLTrainer` 由 `titaninfra` 和 `titaninfra.rl` 导出）。`tests/test_public_examples.py` 使用真实配置模型和调度校验器验证完整 Pretrain/SFT 配置和可安全导入的原生 RL recipe（GRPO、PPO、工具/消息环境、RLGym 与 IF gym）。

公开版包含仓库根目录下除 `internal/` 以外的所有已跟踪文件。发布工具根据同一个源提交逐一核对路径、文件模式和 Git 对象。快照测试在开发时检查待公开的文件，在发布后检查全部已跟踪文件。

## 文档修改

在同一个改动中同步两种语言：

- `README.md` ↔ `README.zh-CN.md`
- `docs/en/api.md` ↔ `docs/zh-CN/api.md`
- `docs/en/data.md` ↔ `docs/zh-CN/data.md`
- `docs/en/training.md` ↔ `docs/zh-CN/training.md`
- `docs/en/rl.md` ↔ `docs/zh-CN/rl.md`
- `docs/en/development.md` ↔ `docs/zh-CN/development.md`

示例必须可执行且与当前源码一致。代码注释、Python 文档字符串和 Pydantic 字段说明统一使用英文，内外版本共用同一份源码。

## 提交前

1. 检查最终 diff，确认不包含私有路径、凭据、生成数据集、checkpoint 或 agent 专属文件。
2. 运行相关行为测试与 release 检查。
3. 构建 wheel/sdist 并验证公开导入。
4. 记录 Python/PyTorch/TorchTitan 版本以及未验证的硬件/模型组合。
5. 保留 BSD 3-Clause 和第三方声明。

Pull request 流程见 [CONTRIBUTING.md](../../CONTRIBUTING.md)。
