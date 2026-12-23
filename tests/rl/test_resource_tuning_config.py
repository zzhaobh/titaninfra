import pytest
from pydantic import ValidationError

from titaninfra.monitoring.config import ResourceMonitorConfig


def test_resource_defaults_and_schema_descriptions():
    defaults = {
        "enabled": False,
        "interval_seconds": 5.0,
        "queue_capacity": 32,
        "vllm_scrape": False,
        "training_memory": False,
        "scrape_timeout_seconds": 0.5,
        "scrape_max_bytes": 262144,
    }
    assert ResourceMonitorConfig().model_dump() == defaults
    properties = ResourceMonitorConfig.model_json_schema()["properties"]
    assert properties.keys() == defaults.keys()
    assert all(details["description"] for details in properties.values())


@pytest.mark.parametrize(("capacity", "max_bytes"), [(1, 1024), (1024, 1048576)])
def test_resource_limits_accept_boundaries(capacity, max_bytes):
    config = ResourceMonitorConfig(
        enabled=True,
        interval_seconds=0.25,
        queue_capacity=capacity,
        vllm_scrape=True,
        training_memory=True,
        scrape_timeout_seconds=5,
        scrape_max_bytes=max_bytes,
    )
    assert config.queue_capacity == capacity
    assert config.scrape_max_bytes == max_bytes
    assert config.scrape_timeout_seconds == 5.0


@pytest.mark.parametrize("name", ["interval_seconds", "scrape_timeout_seconds"])
@pytest.mark.parametrize("value", [True, False, 0, -0.1, float("inf"), float("nan")])
def test_resource_durations_reject_invalid_numbers(name, value):
    with pytest.raises(ValidationError) as exc:
        ResourceMonitorConfig.model_validate({name: value})
    assert exc.value.errors()[0]["loc"] == (name,)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("enabled", 1),
        ("vllm_scrape", "true"),
        ("training_memory", 0),
        ("queue_capacity", 0),
        ("queue_capacity", 1025),
        ("queue_capacity", 1.0),
        ("scrape_max_bytes", 1023),
        ("scrape_max_bytes", 1048577),
        ("scrape_max_bytes", "1024"),
        ("scrape_timeout_seconds", 5.01),
        ("unknown_knob", True),
    ],
)
def test_resource_limits_reject_invalid_options(name, value):
    with pytest.raises(ValidationError) as exc:
        ResourceMonitorConfig.model_validate({name: value})
    assert exc.value.errors()[0]["loc"] == (name,)


@pytest.mark.parametrize("name", ["vllm_scrape", "training_memory"])
def test_resource_probes_require_enabled(name):
    with pytest.raises(ValidationError, match="require resources.enabled=True"):
        ResourceMonitorConfig.model_validate({name: True})
