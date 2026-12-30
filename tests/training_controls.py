"""Build the pinned ordinary training configuration without starting a worker."""

from types import SimpleNamespace


def build_ordinary_config(model, train, *, legacy_zero_lr=False, dataloader_cfg=None):
    from titaninfra.engine._pretrain_helpers import build_torchtitan_trainer_config
    from titaninfra.engine.pretrain import build_model_spec
    from titaninfra.utils.resume import CheckpointSetup

    if dataloader_cfg is None:
        dataloader_cfg = SimpleNamespace(max_num_documents=None)
    return build_torchtitan_trainer_config(
        model_spec=build_model_spec(model, train),
        model_config=model,
        train_config=train,
        legacy_zero_lr=legacy_zero_lr,
        hf_assets_path="/fake/tokenizer",
        dump_folder="./outputs",
        dataloader_cfg=dataloader_cfg,
        validator_cfg=None,
        ckpt_setup=CheckpointSetup("checkpoints", "./outputs", None, False),
        ckpt_dir="checkpoints",
    )
