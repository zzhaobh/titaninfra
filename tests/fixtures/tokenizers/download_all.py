#!/usr/bin/env python3
"""Download all tokenizer fixtures from HuggingFace.

Usage:
    python tests/fixtures/tokenizers/download_all.py
    python tests/fixtures/tokenizers/download_all.py --verify [names ...]

Verification is read-only. Save its output and compare the exact local
digests between runs. Paths are relative to tests/fixtures/tokenizers.

Environment:
    HF_ENDPOINT  — override hub URL (default: https://hf-mirror.com for China)

    HF_HUB_OFFLINE or TITANINFRA_SKIP_FIXTURE_DOWNLOAD disables downloads.
Only files that don't exist locally are downloaded; pass --force to re-download all.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

FIXTURES_DIR = Path(__file__).parent

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

# Scout matches Meta revision 92f3b1597a195b523d8d9e5700e57e4fbb8f20d3
# (tokenizer LFS SHA-256 and config Git blob f247c1f80baf853e7fc32d8a4487dd76858a0ef8).
TOKENIZER_REGISTRY = {
    "inkling2_loop": {
        "hf_model_id": "thinkingmachines/Inkling-2-Mini",
        "revision": "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        "files": {
            "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
            "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
            "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"
        }
    },
    "qwen3": {
        "hf_model_id": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "files": {
            "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
        }
    },
    "qwen2_5": {
        "hf_model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "files": {
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"
        }
    },
    "deepseek_v3": {
        "hf_model_id": "deepseek-ai/DeepSeek-V3",
        "revision": "e815299b0bcbac849fa540c768ef21845365c9eb",
        "files": {
            "tokenizer.json": "621ac2e32d0dba658404412318818aaa8ce8cda492e59830109d8da6b517fb41",
            "tokenizer_config.json": "637bcd1a08cf7c772ce6a383196b22930921c79c3c73223c5afc0c7f41545546"
        }
    },
    "deepseek_v4": {
        "hf_model_id": "deepseek-ai/DeepSeek-V4-Flash",
        "revision": "60d8d70770c6776ff598c94bb586a859a38244f1",
        "files": {
            "tokenizer.json": "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
            "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547"
        }
    },
    "llama3": {
        "hf_model_id": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "revision": "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
        "files": {
            "tokenizer.json": "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4",
            "tokenizer_config.json": "24e8a6dc2547164b7002e3125f10b415105644fcf02bf9ad8b674c87b1eaaed6",
            "special_tokens_map.json": "6f38c73729248f6c127296386e3cdde96e254636cc58b4169d3fd32328d9a8ec"
        }
    },
    "llama4": {
        "hf_model_id": "RedHatAI/Llama-4-Scout-17B-16E-Instruct-quantized.w4a16",
        "revision": "a4280ff637441ac5cbb20ef2c5aa3d37591c00ed",
        "files": {
            "tokenizer.json": "172c9eb4beafc72601690da3ccfcede5c2e6806a8d5ec1fca33e22acea8023a4",
            "tokenizer_config.json": "d075130fa39a4098e97e7ef1ceff144990b36bcf98ed15b51e061e83c1561e1e"
        }
    },
    "gpt_oss": {
        "hf_model_id": "openai/gpt-oss-20b",
        "revision": "6cee5e81ee83917806bbde320786a8fb61efebee",
        "files": {
            "tokenizer.json": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
            "tokenizer_config.json": "9279e942392b742d633c7adbb89ebe002c98399db8926a7af5125c726f404070"
        }
    },
    "gemma4": {
        "hf_model_id": "google/gemma-4-12b-it",
        "revision": "43c9d014b231474fa7212dbb48a762566c2b255d",
        "files": {
            "tokenizer.json": "9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb",
            "tokenizer_config.json": "a62f4e85a47c0c136edaaa3a4f591fd6783717299a9def47e5ad03a49f6a5eb9"
        }
    },
    "qwen3_5": {
        "hf_model_id": "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "revision": "9c4b90e1e4ba969fd3b5378b57d966d725f1b86c",
        "files": {
            "tokenizer.json": "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
            "tokenizer_config.json": "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
            "chat_template.json": "5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce"
        }
    },
    "moonlight": {
        "hf_model_id": "moonshotai/Moonlight-16B-A3B",
        "revision": "476b36a473d4467f94469414bef6cee75c9c8172",
        "files": {
            "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
            "tokenization_moonshot.py": "11b6c72b07381146bbde5e987e927b134a5a1a7e22741693024237b53dd23557",
            "tokenizer_config.json": "566eff6d3b862587c620edb402dc76417c582605c79e2c9a4bca333a73f44fcb"
        }
    },
    "kimi_vl": {
        "hf_model_id": "moonshotai/Kimi-VL-A3B-Instruct",
        "revision": "398eede0903cd983a2bfa0cc634e9ac1d843f375",
        "files": {
            "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
            "tokenization_moonshot.py": "0ae85e29c37689fefe41b8bfdb7aebd9a0152defedbf37fae0f8413000512029",
            "tokenizer_config.json": "d7861718cab22c7962e14b4693b4009dd526115cd392dc779069a8173be95703"
        }
    }
}


def offline() -> bool:
    return any(
        os.getenv(key, "").strip().lower() in {"1", "true", "yes", "on"}
        for key in ("HF_HUB_OFFLINE", "TITANINFRA_SKIP_FIXTURE_DOWNLOAD")
    )


def local_name(filename: str) -> str:
    return "chat_template.jinja" if filename == "chat_template.json" else filename


# The registry pins the downloaded JSON. The tokenizer reads either the
# checked-in Jinja file or the string extracted by download_tokenizer.
_QWEN_TEMPLATE_DIGESTS = {
    "d2cb9a5730cdd5f44bce3ada2dc1b0e00c6c59788b6d1c4d8d49c40a274dffb0",
    "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
}


def verify_local(registry: dict) -> list[str]:
    """Check all requested files before returning a complete SHA-256 manifest."""
    lines, errors = [], []
    for name, spec in registry.items():
        for filename, expected in spec["files"].items():
            relative = Path(name) / local_name(filename)
            try:
                actual = hashlib.sha256((FIXTURES_DIR / relative).read_bytes()).hexdigest()
            except OSError as exc:
                errors.append(f"{relative}: {exc.strerror}")
                continue
            accepted = _QWEN_TEMPLATE_DIGESTS if relative.as_posix() == "qwen3_5/chat_template.jinja" else {expected}
            if actual not in accepted:
                errors.append(f"{relative}: SHA256 mismatch, got {actual}")
            lines.append(f"{actual}  {relative.as_posix()}")
    if errors:
        raise ValueError("\n".join(errors))
    return lines


def require_tokenizer(path):
    """Only the gated Scout fixture may be absent on offline runners."""
    if Path(path).name == "llama4" and not all(
        (Path(path) / f).is_file() for f in TOKENIZER_REGISTRY["llama4"]["files"]
    ):
        import pytest

        pytest.skip("llama4 tokenizer fixture unavailable: gated Meta repo; see tests/fixtures/tokenizers/download_all.py")


def download_tokenizer(name: str, spec: dict, *, force: bool = False) -> bool:
    dest_dir = FIXTURES_DIR / name
    for filename, expected in spec["files"].items():
        dest = dest_dir / local_name(filename)
        if dest.is_file() and (not force or offline()):
            continue
        if offline():
            return False
        url = f"{HF_ENDPOINT}/{spec['hf_model_id']}/resolve/{spec['revision']}/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "titaninfra-test-fixtures/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
        except urllib.error.HTTPError as exc:
            if name == "llama4" and exc.code in (401, 403):
                print(f"llama4 tokenizer fixture unavailable: gated Meta repo (HTTP {exc.code})", file=sys.stderr)
                return False
            raise
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch for {name}/{filename}")
        if filename == "chat_template.json":
            data = json.loads(data)["chat_template"].encode()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return True


def check_missing() -> list[str]:
    """Return names of tokenizers with missing files."""
    missing = []
    for name, spec in TOKENIZER_REGISTRY.items():
        dest_dir = FIXTURES_DIR / name
        for f in spec["files"]:
            if not (dest_dir / local_name(f)).is_file():
                missing.append(name)
                break
    return missing


def download_all(*, force: bool = False) -> tuple[int, int]:
    """Download all tokenizers. Returns (success_count, fail_count)."""
    ok = 0
    fail = 0
    for name, spec in TOKENIZER_REGISTRY.items():
        if download_tokenizer(name, spec, force=force):
            ok += 1
        else:
            fail += 1
    return ok, fail


def main():
    parser = argparse.ArgumentParser(description="Download tokenizer fixtures from HuggingFace")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="Re-download even if files exist")
    mode.add_argument("--verify", action="store_true", help="Verify local files and print digests without downloading")
    parser.add_argument("names", nargs="*", help="Specific tokenizers to download (default: all)")
    args = parser.parse_args()

    if args.names:
        registry = {k: v for k, v in TOKENIZER_REGISTRY.items() if k in args.names}
        unknown = set(args.names) - set(TOKENIZER_REGISTRY.keys())
        if unknown:
            print(f"Unknown tokenizers: {unknown}", file=sys.stderr)
            print(f"Available: {sorted(TOKENIZER_REGISTRY.keys())}", file=sys.stderr)
            sys.exit(1)
    else:
        registry = TOKENIZER_REGISTRY

    if args.verify:
        try:
            lines = verify_local(registry)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            sys.exit(1)
        print(*lines, sep="\n")
        return

    print(f"HF endpoint: {HF_ENDPOINT}")
    print(f"Fixtures dir: {FIXTURES_DIR}")
    print()

    ok, fail = 0, 0
    for name, spec in registry.items():
        if download_tokenizer(name, spec, force=args.force):
            ok += 1
        else:
            fail += 1

    print()
    print(f"Done: {ok} ok, {fail} failed")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
