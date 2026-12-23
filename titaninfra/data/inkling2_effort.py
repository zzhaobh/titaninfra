"""Inkling's numeric prompt control shared by RL and the native encoder."""

from typing import Literal

InklingEffortName = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

INKLING_EFFORTS: dict[InklingEffortName, float] = {
    "none": 0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}
