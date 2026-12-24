"""Exercise tokenizer fixture policy without relying on network access."""

import hashlib
import sys
from io import BytesIO
from pathlib import Path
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


def test_verify_prints_only_selected_local_digests(monkeypatch, tmp_path, urlopen, capsys):
    data = b"pinned tokenizer"
    digest = hashlib.sha256(data).hexdigest()
    spec = {"files": {"tokenizer.json": digest}}
    monkeypatch.setattr(fixtures, "TOKENIZER_REGISTRY", {"present": spec, "absent": spec})
    path = tmp_path / "present"
    path.mkdir()
    (path / "tokenizer.json").write_bytes(data)
    monkeypatch.setattr(sys, "argv", ["download_all.py", "--verify", "present"])
    fixtures.main()
    assert capsys.readouterr().out == f"{digest}  present/tokenizer.json\n"
    urlopen.assert_not_called()


def test_verify_reports_every_failure_without_writes(monkeypatch, tmp_path, urlopen, capsys):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    path = tmp_path / "llama3"
    path.mkdir()
    (path / "tokenizer.json").write_bytes(b"damaged")
    monkeypatch.setattr(sys, "argv", ["download_all.py", "--verify", "llama3", "deepseek_v4"])
    with pytest.raises(SystemExit) as error:
        fixtures.main()
    assert error.value.code == 1
    output = capsys.readouterr()
    assert not output.out
    assert "llama3/tokenizer.json" in output.err and "SHA256 mismatch" in output.err
    assert "deepseek_v4/tokenizer_config.json" in output.err
    assert (path / "tokenizer.json").read_bytes() == b"damaged"
    assert not (tmp_path / "deepseek_v4").exists()
    urlopen.assert_not_called()


def test_verify_uses_the_installed_template_not_the_download_container(monkeypatch, tmp_path, urlopen, capsys):
    source = fixtures.TOKENIZER_REGISTRY["qwen3_5"]["files"]["chat_template.json"]
    monkeypatch.setattr(fixtures, "TOKENIZER_REGISTRY", {"qwen3_5": {"files": {"chat_template.json": source}}})
    path = tmp_path / "qwen3_5"
    path.mkdir()
    data = (Path(fixtures.__file__).parent / "qwen3_5/chat_template.jinja").read_bytes()
    (path / "chat_template.jinja").write_bytes(data)
    monkeypatch.setattr(sys, "argv", ["download_all.py", "--verify"])
    fixtures.main()
    assert capsys.readouterr().out == f"{hashlib.sha256(data).hexdigest()}  qwen3_5/chat_template.jinja\n"
    (path / "chat_template.jinja").write_bytes(b"changed")
    (path / "chat_template.json").write_bytes(data)
    with pytest.raises(SystemExit) as error:
        fixtures.main()
    assert error.value.code == 1
    assert "qwen3_5/chat_template.jinja" in capsys.readouterr().err
    urlopen.assert_not_called()


def test_verify_cannot_force_a_download(monkeypatch, urlopen):
    monkeypatch.setattr(sys, "argv", ["download_all.py", "--verify", "--force"])
    with pytest.raises(SystemExit) as error:
        fixtures.main()
    assert error.value.code == 2
    urlopen.assert_not_called()
