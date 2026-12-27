"""Bind RL FlexAttention search policy through TorchTitan's model compiler."""

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.attention import FlexInnerAttention


class RLFlexCompileConfig(LocalCompileConfig):
    """Preserve named regions and compile Flex kernels without a per-shape search."""

    @staticmethod
    def _compile(reference, **kwargs):
        # TorchTitan and Mini's projected attention register this exact options
        # object. Copy it because other models and compiler callbacks share it.
        options = kwargs.get("options")
        if options is FlexInnerAttention.inductor_configs:
            kwargs["options"] = dict(options, max_autotune=False, coordinate_descent_tuning=False)
        return LocalCompileConfig._compile(reference, **kwargs)
