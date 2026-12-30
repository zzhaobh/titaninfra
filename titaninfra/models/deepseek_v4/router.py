# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility imports for the original TitanInfra hash router."""

from .moe import (
    DeepSeekV4Router as DeepSeekV4Router,
)
from .moe import (
    _build_hash_routing_table as _build_hash_routing_table,
)
