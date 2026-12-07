import pytest
from pydantic import ValidationError

from titaninfra.monitoring.config import LoggingConfig


def test_resource_monitor_defaults_and_bounds():
    config = LoggingConfig()
    assert config.resources.enabled is True
    assert config.resources.interval_seconds == 5
    assert config.resources.queue_capacity == 32
    assert config.resources.vllm_scrape is False
    for value in (0, -1, float("inf")):
        with pytest.raises(ValidationError):
            LoggingConfig(resources={"interval_seconds": value})
    with pytest.raises(ValidationError):
        LoggingConfig(resources={"queue_capacity": True})
