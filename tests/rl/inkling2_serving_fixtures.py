"""Fresh worker receipts shared by the Mini serving and sampling tests."""

from titaninfra.rl.backends.vllm import inkling2_dspark


def factory_source():
    return {
        "config": inkling2_dspark._factory_config(),
        "config_sha256": inkling2_dspark.MINI_CONFIG_SHA256,
        "bytes": inkling2_dspark.MTP_SIZE,
        "sha256": inkling2_dspark.MTP_SHA256,
        "witness_sha256": dict.fromkeys(inkling2_dspark._WITNESSES, "a" * 64),
    }


def factory_worker(path, source):
    options = inkling2_dspark.options(path)
    del options["method"]
    return {
        **options,
        "host": "worker-host",
        "pid": 25,
        "gpu_uuid": "1234",
        "proposer": "Inkling2DSparkSpeculator",
        "draft_architecture": "Inkling2DSparkModel",
        "target_architecture": "Inkling2LoopForRL",
        "draft_layer_count": 3,
        "draft_block_size": 8,
        "target_layer_ids": inkling2_dspark.FEATURE_LAYERS,
        "draft_kv_dtypes": ["torch.bfloat16"] * 3,
        "draft_kv_initialized": True,
        "shared_embedding": True,
        "shared_lm_head": True,
        "shared_embedding_norm": True,
        "target_rejection_sampler": "RejectionSampler",
        "processed_logprobs": True,
        "one_hot_draft_proposal": True,
        "routed_experts": True,
        "witness_sha256": dict(source["witness_sha256"]),
        "fold": {
            "start_row": inkling2_dspark._FOLD_START,
            "stop_row": inkling2_dspark._FOLD_START + inkling2_dspark._BLOCK_ROWS,
            "target_rows_sha256": "b" * 64,
            "fold_weight_rows_sha256": "c" * 64,
            "fold_bias_rows_sha256": "d" * 64,
        },
    }


def idle_split_receipt():
    kinds = {"local": {}, "global": {}}
    return {
        "worker_pid": 1234,
        "restored": False,
        "layers": [
            {
                "layer": index,
                "kind": "local" if index % 2 == 0 else "global",
                "calls": 0,
                "native_splits": {},
                "effective_splits": {},
            }
            for index in range(24)
        ],
        "native_splits_by_kind": kinds.copy(),
        "effective_splits_by_kind": kinds.copy(),
    }
