"""TorchTitan trainer adapter for runs without scalar windows."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
from torchtitan.observability.logging import Color, NoColor
from torchtitan.observability.metrics import MetricsProcessor, _get_metrics_rank


class DiagnosticMetrics(MetricsProcessor):
    """Keep explicitly requested probe destinations without a device timer or a pending loss."""

    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        pass

    scalars_enabled = False
    gpu_peak_flops = None
    step_last_log = None
    ntokens_since_last_log = 0

    def __init__(
        self,
        config,
        *,
        parallelism_context,
        device_memory_monitor,
        dump_folder="./outputs",
        pp_schedule="1F1B",
        config_dict=None,
        tag=None,
        has_quantization=False,
    ):
        self.config = config
        self.color = NoColor() if config.disable_color_printing else Color()
        self.loggers = []
        if not config.loggers:
            return
        # Follow the rank selection of the pinned processor. Its regular
        # constructor also starts a scalar window and resets device peaks.
        rank = torch.distributed.get_rank()
        owner = _get_metrics_rank(parallelism_context=parallelism_context, pp_schedule=pp_schedule)
        directory = Path(dump_folder) / config.save_tb_folder / datetime.now().strftime("%Y%m%d-%H%M")
        if config.save_for_all_ranks:
            directory /= f"rank_{rank}"
        for sink in config.loggers:
            if rank == owner or (config.save_for_all_ranks and not sink.metrics_rank_only):
                self.loggers.append(sink.build(log_dir=str(directory), config_dict=config_dict, tag=tag))

    def should_log(self, step):
        return False

    def reset(self):
        # The upstream validator still increments this counter when evaluating.
        self.ntokens_since_last_log = 0

    def flush(self):
        pass

    def log_blocks(self, values, step):
        self.step_last_log = step
        for logger in self.loggers:
            logger.log(dict(values), step)

    def log_validation(self, loss, step, extra_metrics=None):
        # Grain validation routes independently enabled block metrics directly.
        pass
