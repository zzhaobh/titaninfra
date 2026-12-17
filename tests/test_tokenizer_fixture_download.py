"""Exercise tokenizer fixture policy without relying on network access."""

from io import BytesIO
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from tests.fixtures.tokenizers import download_all as fixtures


@pytest.fixture
def urlopen(monkeypatch, tmp_path):
    monkeypatch.setattr(fixtures, "FIXTURES_DIR", tmp_path)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TITANINFRA_SKIP_FIXTURE_DOWNLOAD", raising=False)
    opener = Mock()
    monkeypatch.setattr(fixtures.urllib.request, "urlopen", opener)
    return opener


@pytest.mark.parametrize("flag", ["HF_HUB_OFFLINE", "TITANINFRA_SKIP_FIXTURE_DOWNLOAD"])
def test_offline_no_requests(monkeypatch, tmp_path, urlopen, flag):
    monkeypatch.setenv(flag, "1")
    assert fixtures.download_all(force=True) == (0, len(fixtures.TOKENIZER_REGISTRY))
    urlopen.assert_not_called()
    with pytest.raises(pytest.skip.Exception, match="llama4 tokenizer fixture unavailable"):
        fixtures.require_tokenizer(tmp_path / "llama4")
    fixtures.require_tokenizer(tmp_path / "qwen3")


@pytest.mark.parametrize("code", [401, 403])
def test_only_gated_fixture_can_skip(tmp_path, urlopen, code, capsys):
    urlopen.side_effect = HTTPError("https://example.com", code, "Denied", {}, None)
    assert not fixtures.download_tokenizer("llama4", fixtures.TOKENIZER_REGISTRY["llama4"])
    assert f"HTTP {code}" in capsys.readouterr().err
    with pytest.raises(pytest.skip.Exception, match="gated Meta repo"):
        fixtures.require_tokenizer(tmp_path / "llama4")
    with pytest.raises(HTTPError):
        fixtures.download_tokenizer("qwen3", fixtures.TOKENIZER_REGISTRY["qwen3"])


def test_bad_download_preserves_existing_fixture(tmp_path, urlopen):
    spec = fixtures.TOKENIZER_REGISTRY["llama4"]
    path = tmp_path / "llama4"
    path.mkdir()
    for filename in spec["files"]:
        (path / filename).write_bytes(b"original")
    urlopen.return_value = BytesIO(b"bad")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        fixtures.download_tokenizer("llama4", spec, force=True)
    assert spec["revision"] in urlopen.call_args.args[0].full_url
    assert (path / "tokenizer.json").read_bytes() == b"original"
    fixtures.require_tokenizer(path)
