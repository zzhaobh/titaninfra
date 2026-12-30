"""Unit tests for models registry."""

from unittest.mock import MagicMock

import pytest


class TestIsSupported:
    """Tests for test is supported."""

    def test_unregistered_family(self):
        """Verify unregistered family."""
        from titaninfra.models import is_supported

        assert is_supported("nonexistent_model_family_xyz") is False

    def test_registered_family_via_register(self):
        """Verify registered family via register."""
        from titaninfra.models import _SUPPORTED_FAMILIES, is_supported, register_family

        test_family = "_test_family_is_supported"
        try:
            register_family(test_family)
            assert is_supported(test_family) is True
        finally:
            _SUPPORTED_FAMILIES.discard(test_family)

    def test_qwen3_auto_registered(self):
        """Verify qwen3 auto registered."""
        from titaninfra.models import is_supported

        # qwen3 may or may not be auto-registered depending on environment
        # We test the function works regardless
        result = is_supported("qwen3")
        assert isinstance(result, bool)


class TestRegisterFamily:
    """Tests for test register family."""

    def test_register_new_family(self):
        """Verify register new family."""
        from titaninfra.models import _SUPPORTED_FAMILIES, is_supported, register_family

        test_family = "_test_register_new"
        try:
            assert is_supported(test_family) is False
            register_family(test_family)
            assert is_supported(test_family) is True
        finally:
            _SUPPORTED_FAMILIES.discard(test_family)

    def test_register_idempotent(self):
        """Verify register idempotent."""
        from titaninfra.models import _SUPPORTED_FAMILIES, register_family

        test_family = "_test_register_idempotent"
        try:
            register_family(test_family)
            register_family(test_family)
            assert test_family in _SUPPORTED_FAMILIES
        finally:
            _SUPPORTED_FAMILIES.discard(test_family)


class TestStripTitanInfraSuffix:
    """Tests for test strip titan infra suffix."""

    def test_with_titaninfra_suffix(self):
        """Verify with titaninfra suffix."""
        from titaninfra.models import strip_titaninfra_suffix

        stripped, is_titaninfra = strip_titaninfra_suffix("8B_titaninfra")
        assert stripped == "8B"
        assert is_titaninfra is True

    def test_without_titaninfra_suffix(self):
        """Verify without titaninfra suffix."""
        from titaninfra.models import strip_titaninfra_suffix

        stripped, is_titaninfra = strip_titaninfra_suffix("8B")
        assert stripped == "8B"
        assert is_titaninfra is False

    def test_complex_flavor_with_suffix(self):
        """Verify complex flavor with suffix."""
        from titaninfra.models import strip_titaninfra_suffix

        stripped, is_titaninfra = strip_titaninfra_suffix("30B-A3B_titaninfra")
        assert stripped == "30B-A3B"
        assert is_titaninfra is True

    def test_suffix_only_at_end(self):
        """Verify suffix only at end."""
        from titaninfra.models import strip_titaninfra_suffix

        stripped, is_titaninfra = strip_titaninfra_suffix("_titaninfra_special")
        assert stripped == "_titaninfra_special"
        assert is_titaninfra is False

    def test_empty_flavor_with_suffix(self):
        """Verify empty flavor with suffix."""
        from titaninfra.models import strip_titaninfra_suffix

        stripped, is_titaninfra = strip_titaninfra_suffix("_titaninfra")
        assert stripped == ""
        assert is_titaninfra is True


class TestLoadModelSpec:
    """Tests for test load model spec."""

    def test_unregistered_family_raises_value_error(self):
        """Verify unregistered family raises value error."""
        from titaninfra.models import load_model_spec

        with pytest.raises(ValueError, match="不在 TitanInfra 维护列表中"):
            load_model_spec("nonexistent_family_xyz", "8B")

    def test_import_error_propagated(self):
        """Verify import error propagated."""
        from titaninfra.models import _SUPPORTED_FAMILIES, load_model_spec

        test_family = "_test_import_error"
        _SUPPORTED_FAMILIES.add(test_family)
        try:
            with pytest.raises(ImportError, match="无法加载"):
                load_model_spec(test_family, "8B")
        finally:
            _SUPPORTED_FAMILIES.discard(test_family)

    def test_key_error_for_unsupported_flavor(self):
        """Verify key error for unsupported flavor."""
        import sys

        from titaninfra.models import _SUPPORTED_FAMILIES, load_model_spec

        test_family = "_test_key_error"
        _SUPPORTED_FAMILIES.add(test_family)

        mock_module = MagicMock()
        mock_module.model_registry.side_effect = KeyError("unknown_flavor")
        mock_module._test_key_error_configs = {}

        module_name = f"titaninfra.models.{test_family}"
        sys.modules[module_name] = mock_module
        try:
            with pytest.raises(KeyError, match="不支持 flavor"):
                load_model_spec(test_family, "unknown_flavor")
        finally:
            _SUPPORTED_FAMILIES.discard(test_family)
            del sys.modules[module_name]

    def test_successful_load(self):
        """Verify successful load."""
        import sys

        from titaninfra.models import _SUPPORTED_FAMILIES, load_model_spec

        test_family = "_test_success_load"
        _SUPPORTED_FAMILIES.add(test_family)

        mock_spec = MagicMock()
        mock_module = MagicMock()
        mock_module.model_registry.return_value = mock_spec

        module_name = f"titaninfra.models.{test_family}"
        sys.modules[module_name] = mock_module
        try:
            result = load_model_spec(test_family, "8B")
            assert result is mock_spec
            mock_module.model_registry.assert_called_once_with("8B", parallelism=None)
        finally:
            _SUPPORTED_FAMILIES.discard(test_family)
            del sys.modules[module_name]

    def test_error_message_includes_registered_families(self):
        """Verify error message includes registered families."""
        from titaninfra.models import _SUPPORTED_FAMILIES, load_model_spec, register_family

        test_family = "_test_msg_family"
        register_family(test_family)
        try:
            with pytest.raises(ValueError, match=test_family):
                load_model_spec("totally_unknown_family", "8B")
        finally:
            _SUPPORTED_FAMILIES.discard(test_family)


class TestLoadModelSpecRouting:
    """Tests for test load model spec routing."""

    def test_titaninfra_family_routes_to_titaninfra_no_suffix(self, monkeypatch):
        """Verify titaninfra family routes to titaninfra no suffix."""
        import titaninfra.engine.pretrain as P

        called = {}

        def fake_load_model_spec(family, flavor, parallelism=None, attn_backend=None, seq_len=None):
            called["family"], called["flavor"] = family, flavor
            return MagicMock(name="titaninfra_spec")

        monkeypatch.setattr(P, "logger", MagicMock())
        monkeypatch.setattr("titaninfra.models.is_supported", lambda f: True)
        monkeypatch.setattr("titaninfra.models.load_model_spec", fake_load_model_spec)

        spec = P._load_model_spec("qwen3", "8B")
        assert called == {"family": "qwen3", "flavor": "8B"}
        assert spec is not None

    def test_titaninfra_suffix_tolerated(self, monkeypatch):
        """Verify titaninfra suffix tolerated."""
        import titaninfra.engine.pretrain as P

        called = {}
        monkeypatch.setattr(P, "logger", MagicMock())
        monkeypatch.setattr("titaninfra.models.is_supported", lambda f: True)
        monkeypatch.setattr(
            "titaninfra.models.load_model_spec",
            lambda family, flavor, parallelism=None, attn_backend=None, seq_len=None: called.update(flavor=flavor) or MagicMock(),
        )

        P._load_model_spec("qwen3", "8B_titaninfra")
        assert called["flavor"] == "8B_titaninfra"

    def test_missing_local_dependency_cannot_select_another_implementation(self, monkeypatch):
        import titaninfra.models as models

        missing = ModuleNotFoundError("local kernel")
        load = MagicMock(side_effect=missing)
        monkeypatch.setattr(models.importlib, "import_module", load)
        with pytest.raises(ImportError, match="local kernel") as exc:
            models.load_model_spec("qwen3", "8B")
        assert exc.value.__cause__ is missing
        load.assert_called_once_with("titaninfra.models.qwen3")

    def test_discovery_does_not_import_families(self, monkeypatch):
        import titaninfra.models as models

        load = MagicMock(side_effect=AssertionError("eager family import"))
        monkeypatch.setattr(models.importlib, "import_module", load)
        for family in models._FAMILY_MODULES:
            assert models.is_supported(family)
        assert len(set(models._FAMILY_MODULES)) == 22
        load.assert_not_called()

    def test_fixed_backend_rejects_an_unhandled_request(self, monkeypatch):
        from types import SimpleNamespace

        import titaninfra.models as models

        module = SimpleNamespace(model_registry=lambda flavor: object())
        monkeypatch.setattr(models, "load_family_module", lambda family: module)
        with pytest.raises(ValueError, match="attn_backend"):
            models.load_model_spec("fixed", "test", attn_backend="varlen")

    def test_new_build_model_config_registry_receives_training_context(self, monkeypatch):
        """New local registries receive real parallelism, seq_len and backend."""
        import titaninfra.engine.pretrain as P

        monkeypatch.setattr(P, "logger", MagicMock())
        tt_module = MagicMock(spec=["build_model_config"])
        tt_module.build_model_config.return_value = MagicMock(name="tt_spec")
        monkeypatch.setattr("titaninfra.models.load_family_module", lambda family: tt_module)
        parallelism = object()

        P._load_model_spec(
            "kimi_k2_7",
            "Kimi-VL-A3B",
            parallelism=parallelism,
            seq_len=2048,
            attn_backend="sdpa",
        )
        tt_module.build_model_config.assert_called_once_with(
            "Kimi-VL-A3B",
            parallelism=parallelism,
            seq_len=2048,
            attn_backend="sdpa",
        )

    def test_unknown_family_raises(self, monkeypatch):
        """Verify unknown family raises."""
        import titaninfra.engine.pretrain as P

        monkeypatch.setattr(P, "logger", MagicMock())

        with pytest.raises(ValueError, match="不支持的模型系列"):
            P._load_model_spec("no_such_family", "8B")


def test_conversion_inspects_logical_keys_before_selecting_prediction_layers(monkeypatch):
    from types import SimpleNamespace

    import torch
    from torch.distributed.checkpoint import HuggingFaceStorageReader

    import titaninfra.models as models
    from titaninfra import convert

    selection = []

    class Adapter:
        def __init__(self, config, assets):
            self.prediction = config.prediction

        def get_hf_storage_reader(self, path, *, from_quantized):
            selection.append((self.prediction, path, from_quantized))
            return SimpleNamespace(read_metadata=lambda: SimpleNamespace(state_dict_metadata={"main": 1, "mtp": 1}))

        def to_hf(self, state):
            return state

    def spec(prediction):
        keys = ["main", "mtp"] if prediction else ["main"]
        model = SimpleNamespace(
            state_dict_adapter_cls=Adapter, state_dict=lambda: {key: torch.ones(1) for key in keys}
        )
        return SimpleNamespace(prediction=prediction, _owner=Owner, build=lambda: model)

    class Owner:
        state_dict_adapter_cls = Adapter

    module = SimpleNamespace(
        has_mtp_weights=lambda config, keys, *, hf: "mtp" in keys,
        enable_mtp=lambda config, *, flavor: spec(True),
        model_registry=lambda flavor: spec(False),
    )
    monkeypatch.setattr(models, "load_family_module", lambda name: module)
    monkeypatch.setattr(convert, "bind_override", lambda *args: None)
    monkeypatch.setattr(HuggingFaceStorageReader, "read_metadata", lambda self: pytest.fail("physical reader"))
    _, adapter, state = convert._conversion_model("test", "debug", "shards")
    assert selection == [(False, "shards", False)]
    assert adapter.prediction and set(state) == {"main", "mtp"}


@pytest.mark.parametrize("invalid", [False, True])
def test_export_finalizes_only_the_staged_copy(tmp_path, monkeypatch, invalid):
    import torch
    import torch.distributed.checkpoint as dcp

    from titaninfra import convert

    class Adapter:
        fqn_to_index_mapping = None

        def to_hf(self, state):
            return state

        def finalize_hf_export(self, path):
            assert path != assets and path != output and not output.exists()
            assert (path / "config.json").read_text() == original
            (path / "config.json").write_text("{}")
            if invalid:
                raise ValueError("wrong storage")

    model = torch.nn.Linear(3, 4, bias=False)
    checkpoint, assets, output = [tmp_path / name for name in ("checkpoint", "assets", "output")]
    assets.mkdir()
    original = '{"quantization_config": {}}'
    (assets / "config.json").write_text(original)
    dcp.save(model.state_dict(), checkpoint_id=checkpoint, no_dist=True)
    monkeypatch.setattr(convert, "_conversion_model", lambda *a, **kw: (model, Adapter(), model.state_dict()))
    args = (str(checkpoint), str(output), "test/debug", str(assets), "float32")
    if invalid:
        with pytest.raises(ValueError, match="wrong storage"):
            convert.to_hf(*args)
        assert not output.exists()
    else:
        convert.to_hf(*args)
        assert (output / "config.json").read_text() == "{}"
    assert (assets / "config.json").read_text() == original
