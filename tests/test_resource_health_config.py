import pytest
from pydantic import ValidationError

from titaninfra.config import PeriodicDiagnosticsConfig


def test_resource_monitor_defaults_and_bounds():
    config = PeriodicDiagnosticsConfig()
    assert config.resources.enabled is False
    assert config.resources.training_memory is False
    assert config.resources.interval_seconds == 5
    assert config.resources.queue_capacity == 32
    assert config.resources.vllm_scrape is False
    for value in (0, -1, float("inf")):
        with pytest.raises(ValidationError):
            PeriodicDiagnosticsConfig(resources={"interval_seconds": value})
    with pytest.raises(ValidationError):
        PeriodicDiagnosticsConfig(resources={"queue_capacity": True})


@pytest.mark.parametrize('switch', ['vllm_scrape', 'training_memory'])
@pytest.mark.parametrize('enabled', [None, False])
def test_resource_subswitch_requires_explicit_enable(switch, enabled):
    resources = {switch: True}
    if enabled is not None:
        resources['enabled'] = enabled
    with pytest.raises(ValueError, match='enabled=True'):
        PeriodicDiagnosticsConfig(resources=resources)


@pytest.mark.parametrize('switches', [{}, {'vllm_scrape': True}, {'training_memory': True},
                                    {'vllm_scrape': True, 'training_memory': True}])
def test_resource_monitor_explicit_opt_in(switches):
    config = PeriodicDiagnosticsConfig(resources={'enabled': True, **switches})
    assert config.resources.enabled is True
    for name, value in switches.items():
        assert getattr(config.resources, name) is value
