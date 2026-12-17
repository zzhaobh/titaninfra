from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def checker():
    pytest.importorskip("vllm")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from vllm.model_executor.model_loader.weight_checksum import compute_tensor_digests

    from titaninfra.rl.backends.vllm.digest_extension import DigestWorker, digest_middleware

    model = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
    prefix = "dp0:pp0:pcp0:tp0:"
    worker = DigestWorker()
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker._weight_checksum_prefix = lambda: prefix
    expected = {prefix + k: v for k, v in compute_tensor_digests(model).items()}
    worker.compute_weight_checksums = lambda: expected

    async def rpc(method, *, args):
        return [getattr(worker, method)(*args)]

    app = FastAPI()
    app.state.engine_client = SimpleNamespace(collective_rpc=rpc)
    app.middleware("http")(digest_middleware)

    @app.post("/weight_checker")
    async def stock(body: dict):
        return body

    with TestClient(app) as client:
        yield client, model, expected, prefix, worker


def test_sampled_bytes_match_stock_and_detect_corruption(checker, monkeypatch):
    client, model, expected, prefix, _ = checker
    path = "/weight_checker"
    assert client.post(path, json={"action": "reset"}).json() == {"action": "reset"}
    assert client.post(path, json={"action": "checksum"}).json() == {
        "checksums": expected, "supports_tensor_names": True,
    }
    name = prefix + "weight"
    body = {"action": "checksum", "tensor_names": [name]}
    cpu = torch.Tensor.cpu
    copied = []

    def record(tensor):
        copied.append(tensor.data_ptr())
        return cpu(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", record)
    assert client.post(path, json=body).json()["checksums"] == {name: expected[name]}
    assert copied == [model.weight.data_ptr()]
    model.weight.detach().view(torch.uint8)[0, 0] ^= 1
    assert client.post(path, json=body).json()["checksums"][name] != expected[name]


@pytest.mark.parametrize("names", [None, [], [1], "weight", ["missing"], ["a", "a"], list(map(str, range(65)))])
def test_invalid_sample_rejected(checker, names):
    client = checker[0]
    response = client.post("/weight_checker", json={"action": "checksum", "tensor_names": names})
    assert response.status_code == 400


def test_incompatible_worker_hook_fails(checker):
    client, _, _, prefix, worker = checker
    worker._weight_checksum_prefix = lambda rank: str(rank)
    with pytest.raises(TypeError, match="rank"):
        client.post("/weight_checker", json={"action": "checksum", "tensor_names": [prefix + "bias"]})
