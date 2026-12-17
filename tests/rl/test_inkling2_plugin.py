import sys
from types import SimpleNamespace
from unittest.mock import Mock


def test_registration(monkeypatch):
    from titaninfra.rl.backends.vllm.inkling2_rl import register

    registry = Mock()
    config = SimpleNamespace(has_no_defaults_at_init=False)
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(ModelRegistry=registry))
    monkeypatch.setitem(sys.modules, 'vllm.models.inkling2.configs', SimpleNamespace(Inkling2LoopMMConfig=config))
    monkeypatch.delenv('INKLING_MULTIMEM_AR', raising=False)
    register()
    assert config.has_no_defaults_at_init
    assert {call.args[0] for call in registry.register_model.call_args_list} == {
        'Inkling2LoopForConditionalGeneration', 'Inkling2ForConditionalGeneration',
    }


def test_reload_scope():
    from titaninfra.rl.backends.vllm.inkling2_rl import install_in_place

    class Engine:
        start_weight_update = Mock()
        finish_weight_update = Mock()

    start, finish = Engine.start_weight_update, Engine.finish_weight_update
    install_in_place(Engine)
    engine = Engine()
    engine.model = SimpleNamespace(inkling_bf16=True)
    engine.start_weight_update()
    engine.finish_weight_update()
    start.assert_not_called()
    finish.assert_not_called()
    engine.model = object()
    engine.start_weight_update()
    engine.finish_weight_update()
    start.assert_called_once_with(engine)
    finish.assert_called_once_with(engine)
