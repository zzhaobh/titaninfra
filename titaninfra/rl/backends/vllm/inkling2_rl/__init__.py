# SPDX-License-Identifier: Apache-2.0
# Adapted for BF16 full fine-tuning from erictang000/SkyRL@inkling2-support and vLLM #73629 / #73114.
import os


def register():
    from vllm import ModelRegistry
    from vllm.models.inkling2.configs import Inkling2LoopMMConfig

    os.environ['INKLING_MULTIMEM_AR'] = '0'
    Inkling2LoopMMConfig.has_no_defaults_at_init = True
    for name in ('Inkling2', 'Inkling2Loop'):
        ModelRegistry.register_model(f'{name}ForConditionalGeneration', f'{__name__}.model:{name}ForRL')


def install_in_place(engine):
    if getattr(engine, '_inkling_in_place', False):
        return
    start, finish = engine.start_weight_update, engine.finish_weight_update

    def begin(self):
        if not getattr(self.model, 'inkling_bf16', False):
            return start(self)
        if getattr(self, '_plan_metadata', None):
            raise ValueError('Inkling BF16 requires eager load_weights')

    def end(self):
        if not getattr(self.model, 'inkling_bf16', False):
            return finish(self)

    engine.start_weight_update = begin
    engine.finish_weight_update = end
    engine._inkling_in_place = True


def plugin():
    if os.getenv("TITANINFRA_INKLING2_RL") != "1":
        return
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine

    register()
    install_in_place(NCCLWeightTransferEngine)
