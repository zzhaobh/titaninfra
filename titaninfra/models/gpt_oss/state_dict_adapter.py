"""Re-export the upstream GPT-OSS state-dict adapter.

The adapter is maintained in torchtitan.models.gpt_oss.state_dict_adapter.
This module keeps the TitanInfra import path used by the contract tests and
checkpoint conversion tooling.
"""

from torchtitan.models.gpt_oss.state_dict_adapter import GptOssStateDictAdapter

__all__ = ["GptOssStateDictAdapter"]
