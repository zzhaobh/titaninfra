# 离线 Checkpoint 评估

[English](../en/eval.md) · [Python · EvalConfig](public-api.md#evalconfig) · [README](../../README.zh-CN.md) · [Message 系统完整规范](message-system.md)

`python -m titaninfra.eval` 提供手动、完全离线的 checkpoint 评估入口。提示词编码与输出解析始终走
TitanInfra 原生 family encoder（`render_prompt` / `parse_completion` / `stop_policy_for`），推理使用
vLLM token-in/token-out；评估生产路径不会调用 Jinja `apply_chat_template`。

断网前请准备好本地 vLLM、Transformers、tokenizer 与模型权重。数学判分需安装 `eval` extra
（`math_verify`），读取 `save_to_disk` 数据集需 `datasets`，DCP 导出需训练栈依赖。`--trust-remote-code`
仅在代码已审查的本地模型上开启。

## 运行与多 Checkpoint 对比

这里对生成的答案评分。要核对 `full_preload` 训练的二值损失掩码，请单独检查[编码标签](api.md#to_ir_messages)。

用同一组纯文本问题对比 Kimi-VL-A3B Thinking（16B MoE）的两个检查点。两次评估使用同一套配套的本地分词器。允许执行本地 Python 代码前，请先审查 `tokenization_moonshot.py`。

将 `--checkpoint` 指向两份完整的本地 HF 目录，随检查点一起修改 `--step` 和 `--output-dir`。两次运行保持任务、数据、渲染器和解码参数一致，便于 `compare` 对照两份报告。

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Evaluate an exported HF checkpoint
python -m titaninfra.eval run --checkpoint /models/kimi-vl/step-100 --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-remote-code \
  --task gsm8k --data /data/gsm8k.jsonl --output-dir /eval/kimi-100 --step 100

# Change checkpoint, output directory and step together. Keep the tokenizer fixed.
python -m titaninfra.eval run --checkpoint /models/kimi-vl/step-200 --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-remote-code \
  --task gsm8k --data /data/gsm8k.jsonl --output-dir /eval/kimi-200 --step 200

# Compare checkpoints on identical task, data, renderer, and sampling settings
python -m titaninfra.eval compare /eval/kimi-100/summary.json /eval/kimi-200/summary.json \
  --output-dir /eval/trend

# Script entry point (same CLI)
python scripts/eval/run_offline_eval.py run --checkpoint /models/Kimi-VL-A3B-Thinking --family kimi_vl \
  --task jsonl --data /data/questions.jsonl --output-dir /eval/kimi --trust-remote-code
```

每次导出和评估请使用独立的新目录或空目录，且不得与源 checkpoint、HF assets 或导出目录重叠。DCP 输入要求
存在 `.metadata`，并提供匹配的 `--model-name` 与 `--hf-assets`。可用 `--tokenizer` 单独指定本地
tokenizer；目录名不是 `step-N` 时用 `--step` 显式记录步数。设置 `--max-model-len` 后，若提示词长度加上
`--max-new-tokens`（默认 1024）超出上下文，会在推理前直接报错。默认每个提示词采样 1 次（`n=1`，
`temperature=0`）。每次 `run` 结束会关闭内部创建的 vLLM 引擎以释放显存。

直接评估 DCP 时，`--checkpoint-format dcp` 会先在 CPU 上导出。请同时指定 `--model-name kimi_k2_7/Kimi-VL-A3B`、配套的 `--hf-assets` 和新的 `--export-dir`。导出工具不会复制 `tiktoken.model` 和 `tokenization_moonshot.py`，所以 `--tokenizer` 仍应指向已审查的 Thinking 目录。若推理后端还需要模型代码，先备齐两份本地 HF 目录，再运行上面的命令。

## Python API（Jupyter）

每个 `Evaluator` 只加载一次模型。`render` 只编码提示词。可以用 `with Evaluator(...) as ev:` 自动释放资源，也可以像下例一样调用 `ev.close()`，关闭后仍可查看结果。

`run` 接受可迭代的样本行、本地 JSONL 文件或已保存的数据集。默认每批 64 条，`batch_size=None` 时一次提交全部样本。`run` 和 `compare` 的 `output_dir` 均可省略，之后可用 `save` 将兼容 CLI 的产物写到新目录或空目录。对比时请使用相同的数据和配置。即使 `temperature=0`，MoE 模型在不同运行间仍可能有波动。

```python
from titaninfra.eval import Evaluator, compare

ev = Evaluator("/models/Kimi-VL-A3B-Thinking", family="kimi_vl", max_model_len=8192, trust_remote_code=True)
try:
    display(ev.render("What is 6 * 7?"))
    display(ev.generate("What is 6 * 7?"))
    sample = ev.run("gsm8k", [{"question": "What is 6 * 7?", "answer": "#### 42"}])
    res = ev.run("gsm8k", "/data/gsm8k.jsonl", limit=16, batch_size=8, step=100)
finally:
    ev.close()

display(res, res.metrics, res.to_pandas())
res.wrong().show(5)
res.save("/eval/run-1")
compare([res, "/eval/other/summary.json"]).show()
```

## 任务与输入格式

输入支持本地 `.jsonl` 文件或 `datasets.save_to_disk()` 目录（`DatasetDict` 用 `--split test` 选择
split），`--limit N` 取前 N 条。

- `gsm8k`：要求 `question` 与含 `#### <number>` 的 `answer`；使用 `Decimal` 数值比较（`numeric-v2` 取文中最后出现的
  `#### <number>` 或 `\boxed{...}`，均无则接受纯数字串，支持千分位与正负号）。
- `math500`：要求 `problem` 与 `answer`；对 `\boxed{}` 预测使用 `math_verify` 判分。
- `jsonl`：要求 `gold`，且 `question` 与 `messages` 二选一；默认在统一换行与首尾空白后做 `exact` 匹配。
  可用 `--scorer` 覆盖默认判分器。

```jsonl
{"id":"one","question":"What is 1+1? Reply with a digit.","gold":"2"}
{"id":"two","messages":[{"role":"system","content":"Reply briefly."},{"role":"user","blocks":[{"type":"text","text":"Repeat hello"}]}],"gold":"hello"}
```

当前仅支持以 `user` 消息结尾的纯文本提示词。图像、工具及不支持的 thinking block 会显式报错，不会静默回退到
Jinja。模型 family 必须声明 `stop_policy`：显式为空的 `stop_token_ids` 合法，缺失 policy 会直接终止运行。

## 产物与指标口径

每次运行先写 `samples.jsonl`（逐样本的 prompt/completion token IDs、原始文本、解析后 content、得分、
结束原因及 parser/scorer 诊断），全部完成后再原子发布 `summary.json`（`status: "complete"`）。中途失败的
运行不会留下已完成的 summary。

- 只对 `parse_completion(...).content` 判分，避免 reasoning 过程污染答案提取。
- `finish_reason == "length"` 记为 `truncated` 且主指标记 0 分（即使截断前出现正确答案）；同时报告
  `truncated_rate` 与 `accuracy_on_stopped`。
- 模型输出不符合 family 语法导致解析失败时记 0 分并计入 `counts.unparseable`；若引擎报告命中 family
  stop/EOS token 却未保留终止 token ID，则判定为引擎契约错误并整轮失败，避免把引擎配置问题误判为模型退化。
- `compare` 会严格校验数据 hash、渲染后 prompt token hash、任务、判分器、判分器版本、prompt 版本、
  family、renderer 版本、stop token IDs 与采样参数一致，然后生成 `comparison.csv` 与 `comparison.md`，
  列出相邻 checkpoint 的准确率变化（百分点）。

## 运行间波动

对 MoE 模型，`temperature=0` 在 vLLM 上也不保证跨次运行逐 token 完全一致：连续批处理与专家 GEMM 的
归约顺序可能翻转接近平局的 token，从而改变推理路径。不要用极小样本（例如 8 条，单题翻转即 12.5 个
百分点）作为训练稳定性门禁；应使用至少数百条的固定评估集，结合多个 checkpoint 的趋势以及
`truncated_rate`、`unparseable_rate` 共同判断。
