# 按任务查找 Python 公共 API

[English](../en/public-api.md) · [CPT 实战](api.md) · [配置](config.md) · [评测](eval.md)

完整训练从 [Kimi-VL 16B MoE 示例](api.md) 开始。调整其中一个环节时，可从下表查找 `titaninfra` 顶层导出的全部 20 个名称。下文还介绍相关子包。根包在首次访问时才加载对应实现，脚本按需导入即可。

| 任务 | 从 `titaninfra` 导入 |
|---|---|
| [核对本地权重或下载资产](#assets) | `diagnose_hf_checkpoint`、`download_hf_assets` |
| [选择监督范围或检查原生动作提示](#messages) | `MessageMaskConfig`、`MessageCenter` |
| [检查旧版模板格式](#templates) | `list_templates`、`get_template`、`register_template` |
| [准备和打包数据](#records) | `StreamConfig`、`PackStrategy` |
| [执行并检查训练](#training) | `ModelConfig`、`TrainConfig`、`Trainer`、`TrainResult` |
| [监测训练与调节路由](#monitoring) | `DiagnosticsConfig`、`BlockMetricsConfig`、`MoEHealthPlugin`、`MoEBiasSchedule` |
| [转换权重](#conversion) | `to_hf`、`from_hf` |
| [比较曲线与评测回答](#evaluation) | `compare_losses` 及 `titaninfra.eval` 子包 |

<a id="assets"></a>

## 启动训练进程前核对快照

对准备传给 `hf_ckpt_path` 的同一个目录执行[资产检查](api.md#资产与诊断工具)。这些工具也可以从 `titaninfra.tools` 导入。

- `download_hf_assets(repo_id, local_dir=..., asset_types=["tokenizer", "config"])` 在目标下建立以仓库名命名的子目录。先看 `ASSET_PATTERNS`，再用 `additional_patterns` 补齐 Kimi-VL 的 `tiktoken.model` 和 `tokenization_moonshot.py`。信任模型代码前先审查它。`download_all=True` 可能下载大体积权重。函数返回目录，不能指定版本，也不保证文件齐全。
- `diagnose_hf_checkpoint(hf_path, model_name=None, verbose=False)` 返回 `DiagnosisResult`。查看 `all_pass`、`missing_files` 和 `issues`，再逐一核对权重索引引用的文件，便能在分配 GPU 前发现分片缺失。模型张量形状和分词器兼容性仍需另行检查。

<a id="messages"></a>

## 确定哪些词元参与损失

Kimi-VL 纯文本请使用[消息转换示例](api.md#message-格式转换-api)。分三步确认监督是否正确。

1. `titaninfra.data.sft.message_converter.normalize_to_hf_messages(messages, system=None)` 返回 HF 消息及逐条对齐的权重，两者都要保留。`to_ir_messages(messages, family="kimi_vl")` 构造原生消息块，编码前把权重写回每条消息。
2. `titaninfra.data.schema.decode_sample` 接受 JSON 字节或字符串。小文件可用 `decode_jsonl(path)` 和 `decode_json_array(path)` 一次读出带类型的样本列表。结构合法的样本也可能没有可训练的回答。
3. 将原始字典传给 `titaninfra.data.sft.dispatch.tokenize_sample(sample, tokenizer, family="kimi_vl")`。省略 `max_length` 查看完整长度。打包前和下一词元移位后都要检查有多少标签不等于 `-100`。`in_memory` 要求所有受监督词元的有效权重均为 1。

要保留前文且只监督最后一次回答，在消息流上设置 `StreamConfig.message_mask`。此举会选择手动掩码模式。省略显式的 `sft_mask_mode="auto"` 和 `thinking_scale`。切换前检查原始消息权重。此 Kimi-VL 示例只使用权重为 1 的纯文本块，省略工具和推理字段，保持文本倍率为 1。

```python
from titaninfra import MessageMaskConfig, PackStrategy, StreamConfig

chat = StreamConfig(
    local="/data/sft.jsonl",
    data_type="messages",
    family="kimi_vl",
    tokenizer_name="kimi_vl",
    # A single stream gets the whole sampling budget.
    proportion=1.0,
    pack_strategy=PackStrategy.FULL_SAMPLE,
    # Keep native role markers and check that complete samples fit.
    add_bos_eos=False,
    truncate_at_last_segment=False,
    message_mask=MessageMaskConfig(
        # Leave earlier replies visible without training on them.
        history_scope="last_assistant",
    ),
)
```

`history_scope` 还支持全部助手回复 `all_assistant` 和最后一个用户回合 `last_user_turn`。`type_overrides` 按块类型给出默认倍率，块内显式权重优先。图像、工具结果与历史摘要块只接受零权重。`supervise_only` 白名单与 `action` 权重覆盖仅支持 `inkling2_loop` 和 `qwen3`。

**仅限动作协议。** `MessageCenter(tokenizer, family=...)` 目前只接受上述两种模型族。Kimi-VL 推理使用 [Evaluator](#evaluation)。对于支持的动作协议，`render(messages)` 给出词元 ID 和停止策略，`encode_messages(messages, add_generation_prompt=False)` 编码完整对话，`decode_completion(token_ids, finish_reason=...)` 解析回复。异步 `generate(messages, config=..., request_id=..., verify_action=True)` 调用配置好的 vLLM 词元端点，检查上下文预算并复核提示证据。返回的 `MessageResult` 包含提示、词元 ID 和解析后的回复。

<a id="templates"></a>

## 检查旧版提示格式

旧版格式化函数从 `titaninfra.data` 导入。Kimi-VL 训练使用上面的原生编码器。注册模板只会改变当前进程的注册表，不能为框架添加模型支持。

```python
from dataclasses import replace
from titaninfra import get_template, list_templates, register_template
from titaninfra.data import apply_template
from titaninfra.data.templates import validate_messages

messages = [
    {"role": "user", "content": "What is 6 times 7?"},
    {"role": "assistant", "content": "42"},
]
# Use a fresh lowercase name to avoid overwriting a formatter.
name = "local_chat_preview"
if name in list_templates():
    raise ValueError(name)
register_template(replace(get_template("chatml"), name=name))
report = validate_messages(messages, template_name=name)
if not report.is_valid:
    raise ValueError(report.errors)
for text, supervised in apply_template(get_template(name), messages):
    print(supervised, repr(text))
```

`list_templates()` 包含别名。`get_template(name)` 忽略大小写并解析别名，找不到名称时抛出 `ValueError`。`register_template(template)` 会覆盖同名的正式定义。`ChatTemplate` 保存格式规则，`Role` 保存角色前后缀。`infer_template_from_model_name(model_name)` 根据名称推断，可能返回 `None`。

`titaninfra.data.templates.validate_messages` 返回包含错误和警告的 `ValidationResult`。`apply_template` 产出文本与监督标记。支持的模板可用 `add_generation_prompt=True` 追加回答提示。`encode_with_template(tokenizer, template, messages, max_length=4096, train_on_inputs=False)` 还会生成标签，掩码位置为 `IGNORE_INDEX`。`remove_thought(content, thought_words)` 按一对分隔符去除推理文本，仅在数据规范要求时使用。

<a id="records"></a>

## 打包前核对原始行

`titaninfra.data.grain_records.read` 将本地来源打开为带索引的 `Records`。使用计划跟踪的 `split` 和 `stream_id`。读取数据包时打开清单所在目录，沿用这两个字段。原始数据引用外部图像时指定 `media_root`。

```python
from titaninfra.data.grain_records import read

rows = read("/data/raw/sft.parquet", stream_id="messages")
# Bound each read window independently of the training batch size.
budget = 16 * 1024 * 1024
assert len(rows) > 0
preview = rows.take(range(min(3, len(rows))), max_bytes=budget)
for record in preview:
    print(record.ordinal, record.content_digest, record.digest)
# Read in order without building a list of every record.
count = sum(len(batch) for batch in rows.batches(batch_size=16, max_bytes=budget))
assert count == len(rows)
```

`RecordV1.content_digest` 反映载荷内容，`digest` 还绑定来源 ID、行号、划分和流 ID。减小 `batch_size` 可以让读取窗口更容易满足 `max_bytes`，单行超限仍需提高预算。这个参数限制读取，不限制整个进程的内存。

做[往返检查](api.md#grain-cli-and-recordv1-api)时，将完整视图传给 `write(records, dst, format=...)`，也可用 `convert(src, dst, src_format=..., dst_format=...)` 直接转换路径。选择新目标。`inspect(dst, baseline=rows, stats=True)` 会核对顺序与身份。若 `same_content` 成立但 `same_identity` 失败，先查 `ordinal` 和 `field`，再决定能否复用保存的游标。

在 `StreamConfig` 中，连续文本用 `PackStrategy.HARD_TRUNCATE`，完整对话用 `PackStrategy.FULL_SAMPLE`。关闭截断时，检查每条 Kimi-VL 对话移位前的长度是否超过 `seq_len + 1`。内存加载器用 `proportion` 控制打包后的行采样权重。修改打包方法或序列长度后，重新核对实际监督词元比例。

<a id="training"></a>

## 执行训练并核验结果

[五段训练代码](api.md)组成一个脚本。`ModelConfig` 选择模型和并行布局。[Kimi-VL](kimi-vl-5d.md) 示例用 `kimi_k2_7/Kimi-VL-A3B`，四个进程，`dp_shard=4`、`ep=4`。EP 复用进程，保持 `dp_replicate=tp=cp=pp=1`。`TrainConfig` 控制优化器、批量、调度和输出。选择 `data_backend="in_memory"`，用 `proportion` 或 `choose` 时显式给出 `steps`。需要推导步数时单独使用 `repeat`。

`Trainer(model, train, streams, hf_ckpt_path=..., task_name=...)` 立即执行并返回 `TrainResult`。文本和消息混合时进入 CPT。`task_name` 会影响输出目录。下面的函数按示例中的默认路径检查 1,000 步训练。在 `Trainer` 返回后传入 `result` 调用。

```python
from pathlib import Path
from titaninfra import TrainResult
from titaninfra.eval import check_checkpoint_dir, check_train_result

def check_cpt(result: TrainResult) -> None:
    check_train_result(result, expected_stage="cpt", min_steps=1000)
    assert result.model_name == "kimi_k2_7/Kimi-VL-A3B"
    # Check the actual directory because ckpt_dir can be relative.
    root = Path("/outputs/kimi-api-cpt/checkpoints")
    assert (root / "step-1000" / ".metadata").is_file()
    # Inspect shard presence separately from data cursor recovery.
    check_checkpoint_dir(str(root), expect_dataloader_state=False)
```

`steps` 是计划步数，关闭保存时 `ckpt_dir` 可能为 `None`。目录检查函数在零号进程查找有效步骤，可能找到较早的版本。导出前核对指定步骤及其分片。检查 Grain 恢复时用 `checkpoint_format="grain"` 并将 `expected_next` 设为预期的下一个游标。

`titaninfra.eval` 还提供以下专项检查。它们依赖断言，使用时保留 Python 断言。

| 目的 | 用法 |
|---|---|
| 调度是否推进 | `check_checkpoint_resume_continuity(first, second)` 检查阶段相同且步数递增。`check_repeat_scheduling(result, expected_max_steps=...)` 检查推导的步数上限。两者都不能证明回放一致。 |
| CPU 批次的掩码是否正确 | `validate_sft_batch(step, input_dict, labels, seq_len=...)` 检查单批。`make_batch_validator(seq_len, every_n_steps=10)` 创建检查首步和每十步的回调。核对分词器后再传 `expected_markers` 或 `stop_marker_token`。 |
| 摘要是否包含所需字段 | `check_wandb_offline_metrics(dump_folder, required_keys=[...])` 检查指定字段，`check_per_stream_metrics(dump_folder, stream_ids)` 检查各流词元计数，`check_resume_tokens_continuity(first_dir, second_dir)` 检查总数增加。 |
| 指标数值是否合理 | 给 `check_training_health` 和 `check_moe_health_metrics` 传入 `dump_folder`。用 `check_sft_data_health` 和 `check_eval_metrics` 比较损失时，还要传入真实的 `vocab_size`。 |

摘要检查读取 `dump_folder/wandb` 下的 W&B 文件。缺少摘要时可能跳过检查。先确认目标运行及字段存在，再判断检查结果。Trackio 和 JSONL 日志需用对应的读取工具。

<a id="monitoring"></a>

## 区分观测与训练行为调整

在四进程示例中，按[独立日志调度](config.md)让专家负载采样频率低于训练损失。局部采样显示单个进程上的偏斜。组内归约会增加通信，可以识别其他进程是否弥补这种偏斜。参与的进程应使用一致的周期。定时探针要求 `pp=1`。

- `TrainConfig.diagnostics` 接受 `DiagnosticsConfig`。通过 `resources` 配置系统监测。仅在支持的 Grain 训练中把 `BlockMetricsConfig(enabled=True, loss=True, token_counts=True)` 传给 `block_metrics`。损失和计数至少选一个。Kimi-VL 内存加载示例保持关闭。
- 自定义循环用 `MoEHealthPlugin(model_parts, parallel_dims=..., mode="sample")` 观测到期的更新，`mode="window"` 则跨更新累计。在一轮微批次开始前调用一次 `begin_update(step, moe_health=..., ep_reduce=...)`，更新后调用一次 `finish_update(committed=...)`。需要组内归约时，构造插件时传入正的 `ep_reduce_interval` 和带 loss 网格的并行维度。回滚时传 `committed=False`，结束时用 `remove_hooks()` 移除钩子。旧版 `collect(step, trainer)` 接口要求 `mode=None`。
- `titaninfra.monitoring.SVEntropyPlugin` 对权重矩阵采样。降低 `max_layers`、增大 `interval` 可减少 CPU 开销。异步模式需限定 `max_pending` 和 `max_snapshot_bytes`，轮询结果并在退出时调用 `close(step)`。
- 在可调专家偏置的模型上，`TrainConfig.moe_bias_schedule` 会改变路由。`MoEBiasSchedule(calibration_steps=0, calibration_multiplier=50.0, freeze_after=None)` 不启用校准，也不冻结偏置。校准步数为正时，校准期内学习率为零，按倍率调整偏置更新速率。设置 `freeze_after=100` 时，第 100 步仍更新偏置，第 101 步开始冻结。`freeze_expert_bias` 优先。测量监测开销时保持这些设置一致。

<a id="conversion"></a>

## 根据用途选择检查点

- **推理或评测。** 用 `to_hf(dcp_path, output_path, model_name, hf_assets_path=..., export_dtype="bfloat16")` [导出完整步骤](api.md#checkpoint-转换)。默认类型为 `float16`。完整的 HF 分片映射优先于 `max_shard_size`。保留原始 Kimi 快照中的分词器和自定义 Python 模块。
- **初始化新训练。** `from_hf(hf_path, output_path, model_name)` 把未量化的 HF 权重转换成仅含模型的 DCP。两个转换函数都返回路径，分别使用独立的新输出目录。
- **恢复训练。** 保留包含优化器、调度器与数据状态的完整训练检查点。权重往返转换会丢失这些状态。

<a id="evaluation"></a>

## 比较学习曲线和回答

可用 `compare_losses(log_dirs, labels=..., metric="loss", output_path=..., show=False)` 比较条件一致的训练。对齐横轴步数和标签顺序。函数读取 `tb/` 事件或第一个 CSV，按标签返回步数和值，注意排查空曲线。要检查任务正确率，在独立推理进程使用 `titaninfra.eval`。

示例需要显存充足的 GPU、可用的 vLLM、已审查的 Kimi 快照和 [GSM8K 数据](eval.md)。上下文管理器负责关闭后端。`limit` 控制样本总量，`batch_size` 控制每次生成请求的样本数。

```python
from titaninfra.eval import Evaluator

with Evaluator(
    "/models/Kimi-VL-A3B-Thinking",
    family="kimi_vl",
    # Reserve context for both the prompt and response.
    max_model_len=8192,
    max_new_tokens=1024,
    # Enable only for a reviewed local snapshot.
    trust_remote_code=True,
) as ev:
    question = "What is 6 times 7?"
    print(len(ev.render(question).token_ids))
    answer = ev.generate(question, temperature=0.0)
    print(answer.finish_reason, answer.content, answer.diagnostics)
    result = ev.run(
        "gsm8k",
        "/data/gsm8k.jsonl",
        limit=16,
        batch_size=8,
    )
    result.wrong().show(5)
```

`generate` 返回含提示和回复词元 ID 的 `GenerationResult`。`run` 返回 `EvalResult`。给 `run` 传入新的 `output_dir` 保存预测与摘要，并用 `step` 标注检查点。`compare([result, "/eval/other/summary.json"])` 返回可调用 `show()` 的 `ComparisonResult`。对照时保持样本、评分器和解码参数一致。

批处理用 `run_eval(config)`，传入 `EvalConfig`，返回摘要字典。`checkpoint`、`data` 和 `output_dir` 使用 `pathlib.Path` 对象，另指定 `family` 和 `task`。若 `checkpoint_format="dcp"`，还需设置 `model_name`、`hf_assets` 以及独立于报告目录的空 `export_dir`。支持的任务与对照条件见[评测指南](eval.md)。
