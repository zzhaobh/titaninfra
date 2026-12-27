"""Exercise scheduler admission at the shell boundary without GPUs, workers or network access."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/tools/launch_multinode.sh"
MODULE = "titaninfra.planning.admission"
RECIPE = "custom recipe.py"
PLAN = "scheduler plan.json"
LOG_DIR = "debug logs --nnodes=99"

# The CLI owns plan validation. Record exactly what the launcher asks it to
# admit and allow tests to inject a denial without importing the project.
_STUB = r"""#!/bin/bash
case "${0##*/}" in
    python3)
        if [[ $1 == -IS && $2 == */titaninfra/compile_cache/storage.py && -f $2 ]]; then
            printf '%s\n' "$HOME/automatic"
            exit "${STORAGE_RC:-0}"
        fi
        if [[ $1 == -m && $2 == titaninfra.planning.admission ]]; then
            printf '%s\n' "$@" >> "$HOME/admission"
            if [[ -n ${ADMISSION_PYTHON:-} ]]; then
                exec "$ADMISSION_PYTHON" "$@"
            fi
            printf '%s\n' "${ADMISSION_STDOUT}"
            exit "${ADMISSION_RC:-0}"
        fi ;;
    torchrun) ;;
    *) echo "${0##*/}" >> "$HOME/side-effects"; exit 1 ;;
esac
printf '%s\n' "${TITANINFRA_ADMITTED_PLAN-unset}" > "$HOME/digest"
printf '%s\n' "${TORCHINDUCTOR_FX_GRAPH_CACHE-unset}" "${PYTHONHASHSEED-unset}" \
    "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" > "$HOME/build-cache"
printf '%s\n' "${0##*/}" "${NPROC_PER_NODE:-unset}" "$@" >> "$HOME/exec"
"""


@pytest.fixture
def launch(tmp_path):
    # A closed PATH keeps even a failing CLEANUP_STALE=1 regression test
    # away from real process management, network tools and deletion commands.
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("dirname", "basename", "mkdir"):
        (tools / name).symlink_to(shutil.which(name))
    for name in ("torchrun", "python3", "rm", "pkill", "ps"):
        executable = tools / name
        executable.write_text(_STUB)
        executable.chmod(0o755)
    (tmp_path / RECIPE).write_text("raise AssertionError('recipe should never be inspected')\n")
    (tmp_path / PLAN).write_text('{"valid_node_counts": [1, 2, 3, 4]}')

    def run(*args, **env):
        return subprocess.run(
            ["/bin/bash", str(LAUNCHER), *args],
            cwd=tmp_path,
            env={
                "PATH": str(tools),
                "HOME": str(tmp_path),
                "LOCAL_CACHE_ROOT": str(tmp_path / "cache"),
                "TORCHRUN_LOG_DIR": LOG_DIR,
                "MASTER_ADDR": "leader",
                "JOB_ID": "trial",
                "ADMISSION_STDOUT": "a" * 64,
                "TITANINFRA_ADMITTED_PLAN": "b" * 64,
                **env,
            },
            capture_output=True,
            text=True,
            timeout=10,
        )

    return run


def _check(tmp_path, nodes, gpus, *flags):
    assert (tmp_path / "admission").read_text().splitlines() == [
        "-m",
        MODULE,
        "--plan",
        PLAN,
        "--nodes",
        nodes,
        "--gpus-per-node",
        gpus,
        *flags,
    ]


def _check_planned_agent(tmp_path, command, expected):
    assert command[0] == "python3"
    assert command[2:5] == ["-P", "-m", "titaninfra.planning._elastic_launch"]
    assert [arg for arg in command if arg.startswith("--rdzv-backend=")] == ["--rdzv-backend=titaninfra_c10d"]
    assert "--role=rank" in command
    assert (tmp_path / "digest").read_text().splitlines() == [expected]


def _no_launch(tmp_path, result):
    assert result.returncode != 0
    assert "[launch]" not in result.stdout
    for path in ("exec", "side-effects", "cache", LOG_DIR):
        assert not (tmp_path / path).exists(), path


@pytest.mark.parametrize(
    "nodes,elastic",
    [("2", "0"), ("4", "1"), ("2:4", "1")],
)
def test_requested_topology_reaches_admission_and_torchrun_unchanged(launch, tmp_path, nodes, elastic):
    result = launch(
        RECIPE,
        "--note",
        "one argument",
        TITANINFRA_PLAN=PLAN,
        PET_NNODES=nodes,
        PET_NODE_RANK="0",
        NNODES="5",
        PET_NPROC_PER_NODE="8",
        CHOGORI_VGPU="7",
        NPROC_PER_NODE="6",
        ELASTIC=elastic,
        DEBUG="1",
    )
    assert result.returncode == 0, result.stderr
    _check(tmp_path, nodes, "8")
    command = (tmp_path / "exec").read_text().splitlines()
    if elastic == "1":
        _check_planned_agent(tmp_path, command, "a" * 64)
        assert {"--rdzv-id=trial", "--max-restarts=3", "--monitor-interval=5"} <= set(command)
    else:
        assert command[0] == "torchrun" and "--rdzv-backend=static" in command
        assert (tmp_path / "digest").read_text().splitlines() == ["unset"]
    assert [arg for arg in command if arg.startswith("--nnodes=")] == [f"--nnodes={nodes}"]
    assert "--nproc_per_node=8" in command
    assert f"--log-dir={LOG_DIR}" in command
    assert command[-3:] == [RECIPE, "--note", "one argument"]


@pytest.mark.parametrize("nodes", ["2", "2:4"])
def test_real_scheduler_cli_uses_the_whole_saved_sweep_before_torchrun(launch, tmp_path, nodes):
    from tests.test_preflight import _sweep
    from titaninfra.config import preflight

    plan = preflight(**_sweep())
    assert plan.valid_node_counts == (2, 4, 6, 8)
    (tmp_path / PLAN).write_text(plan.to_json(), encoding="utf-8")
    result = launch(
        RECIPE,
        TITANINFRA_PLAN=PLAN,
        PET_NNODES=nodes,
        PET_NPROC_PER_NODE="8",
        ADMISSION_PYTHON=sys.executable,
        PYTHONPATH=os.pathsep.join(filter(None, (str(LAUNCHER.parents[2]), os.environ.get("PYTHONPATH")))),
        CUDA_VISIBLE_DEVICES="",
    )
    _check(tmp_path, nodes, "8")
    if nodes == "2":
        assert result.returncode == 0, result.stderr
        command = (tmp_path / "exec").read_text().splitlines()
        _check_planned_agent(tmp_path, command, json.loads(plan.to_json())["sha256"])
        assert "--nnodes=2" in command
    else:
        assert "cluster.nodes=3 is not approved" in result.stderr
        _no_launch(tmp_path, result)


def test_controller_inherits_the_admitted_allocation(launch, tmp_path):
    result = launch(
        "--controller",
        RECIPE,
        TITANINFRA_PLAN=PLAN,
        CHOGORI_VGPU="4",
        NPROC_PER_NODE="8",
        GPUS_PER_NODE="6",
    )
    assert result.returncode == 0, result.stderr
    _check(tmp_path, "1", "4", "--controller")
    assert (tmp_path / "digest").read_text().splitlines() == ["unset"]
    assert (tmp_path / "exec").read_text().splitlines() == ["python3", "4", RECIPE]


@pytest.mark.parametrize(
    "nodes,flags",
    [("3", []), ("2:4", []), ("1", ["--controller"])],
)
def test_denied_size_or_gap_aborts_before_side_effects(launch, tmp_path, nodes, flags):
    # A scheduler approving {2, 4, 6, 8} rejects 2:4 even though both
    # endpoints are legal. The full interval must reach the validator.
    (tmp_path / PLAN).write_text('{"valid_node_counts": [2, 4, 6, 8]}')
    result = launch(
        *flags,
        RECIPE,
        TITANINFRA_PLAN=PLAN,
        NNODES=nodes,
        NODE_RANK="0" if flags else "1",
        NPROC_PER_NODE="8",
        CLEANUP_STALE="1",
        DEBUG="1",
        ADMISSION_RC="23",
    )
    assert result.returncode == 23
    _check(tmp_path, nodes, "8", *flags)
    _no_launch(tmp_path, result)


@pytest.mark.parametrize(
    "path,gpus",
    [("", "8"), ("missing.json", "8"), (".", "8"), (PLAN, "gpu"), (PLAN, "auto"), (PLAN, "0"), (PLAN, "4x")],
)
def test_plan_requires_a_file_and_an_explicit_positive_gpu_count(launch, tmp_path, path, gpus):
    result = launch(RECIPE, TITANINFRA_PLAN=path, NPROC_PER_NODE=gpus, CLEANUP_STALE="1")
    _no_launch(tmp_path, result)
    assert "TITANINFRA_PLAN" in result.stderr
    assert not (tmp_path / "admission").exists()


@pytest.mark.parametrize(
    "allocation,expected",
    [({}, "gpu"), ({"GPUS_PER_NODE": "auto"}, "auto"), ({"PET_NPROC_PER_NODE": "2"}, "2")],
)
def test_unplanned_controller_accepts_visible_devices_or_an_explicit_budget(launch, tmp_path, allocation, expected):
    result = launch("--controller", RECIPE, **allocation)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "admission").exists()
    assert (tmp_path / "exec").read_text().splitlines() == ["python3", expected, RECIPE]


def test_local_recipe_filename_cannot_override_admitted_size(launch, tmp_path):
    (tmp_path / "--nnodes=9").touch()
    result = launch("--nnodes=9", TITANINFRA_PLAN=PLAN, NPROC_PER_NODE="8", NNODES="2")
    assert result.returncode == 0, result.stderr
    _check(tmp_path, "2", "8")
    command = (tmp_path / "exec").read_text().splitlines()
    assert "--nnodes=9" not in command and command[-1] == "./--nnodes=9"


@pytest.mark.parametrize(
    "nodes,grant,denial",
    [("8:32", "8", None), ("8:33", "8", "cluster.nodes=33"), ("8:32", "4", "NPROC_PER_NODE=4")],
)
def test_grain_elastic_deployment_uses_the_awarded_range_before_provisioning(launch, tmp_path, nodes, grant, denial):
    from tests.test_preflight_scale import _grain_restart
    from titaninfra.config import preflight

    _, recipe = _grain_restart()
    recipe["node_counts"] = range(8, 33)
    plan = preflight(**recipe)
    assert plan.valid_node_counts == tuple(range(8, 33))
    (tmp_path / PLAN).write_text(plan.to_json(), encoding="utf-8")
    result = launch(
        RECIPE,
        TITANINFRA_PLAN=PLAN,
        PET_NNODES=nodes,
        PET_NPROC_PER_NODE=grant,
        PET_NODE_RANK="7",
        PET_RDZV_ID="grain-resize",
        JOB_ID="",
        ELASTIC="1",
        NNODES="1",
        NPROC_PER_NODE="2",
        CLEANUP_STALE="0",
        ADMISSION_PYTHON=sys.executable,
        PYTHONPATH=os.pathsep.join(filter(None, (str(LAUNCHER.parents[2]), os.environ.get("PYTHONPATH")))),
        CUDA_VISIBLE_DEVICES="",
    )
    _check(tmp_path, nodes, grant)
    if denial:
        _no_launch(tmp_path, result)
        assert denial in result.stderr
        return
    assert result.returncode == 0, result.stderr
    command = (tmp_path / "exec").read_text().splitlines()
    _check_planned_agent(tmp_path, command, json.loads(plan.to_json())["sha256"])
    assert {"--nnodes=8:32", "--nproc_per_node=8", "--rdzv-id=grain-resize"} <= set(command)


@pytest.mark.parametrize("stdout", ["", "a" * 63, "A" * 64, "noise\n" + "a" * 64])
def test_invalid_admission_output_stops_before_side_effects(launch, tmp_path, stdout):
    result = launch(RECIPE, TITANINFRA_PLAN=PLAN, NPROC_PER_NODE="8", ADMISSION_STDOUT=stdout, CLEANUP_STALE="1")
    _check(tmp_path, "1", "8")
    _no_launch(tmp_path, result)
    assert "digest" in result.stderr


@pytest.mark.parametrize("args,elastic", [((RECIPE,), "0"), ((RECIPE,), "1"), (("--controller", RECIPE), "0")])
@pytest.mark.parametrize("setting,seed", [(None, None), ("0", "7"), ("1", None), ("1", "0")])
def test_fx_cache_policy_reaches_workers_and_controller(launch, tmp_path, args, elastic, setting, seed):
    overrides = {} if setting is None else {"TORCHINDUCTOR_FX_GRAPH_CACHE": setting}
    if seed is not None:
        overrides["PYTHONHASHSEED"] = seed
    result = launch(*args, ELASTIC=elastic, TITANINFRA_PLAN=PLAN, NPROC_PER_NODE="4", **overrides)
    assert result.returncode == 0, result.stderr
    expected = "0" if setting is None else setting
    assert f"TORCHINDUCTOR_FX_GRAPH_CACHE={expected}" in result.stdout
    assert f"PYTHONHASHSEED={seed or 'random'}" in result.stdout
    assert (tmp_path / "build-cache").read_text().splitlines() == [
        expected,
        seed or "unset",
        str(tmp_path / "cache" / "inductor"),
        str(tmp_path / "cache" / "triton"),
    ]


@pytest.mark.parametrize("setting", ["", "true", "2"])
def test_invalid_fx_cache_setting_stops_before_admission(launch, tmp_path, setting):
    result = launch(RECIPE, TITANINFRA_PLAN=PLAN, NPROC_PER_NODE="4", TORCHINDUCTOR_FX_GRAPH_CACHE=setting)
    _no_launch(tmp_path, result)
    assert "TORCHINDUCTOR_FX_GRAPH_CACHE" in result.stderr
    assert not (tmp_path / "admission").exists()


@pytest.mark.parametrize("args", [(RECIPE,), ("--controller", RECIPE)])
def test_default_storage_reaches_controller_and_workers(launch, tmp_path, args):
    result = launch(*args, LOCAL_CACHE_ROOT="", NPROC_PER_NODE="4")
    assert result.returncode == 0, result.stderr
    base = tmp_path / "automatic"
    assert (tmp_path / "build-cache").read_text().splitlines()[2:] == [str(base / d) for d in ("inductor", "triton")]
    assert all((base / d).is_dir() for d in ("hf", "tmp", "inductor", "triton"))


def test_unavailable_default_stops_before_starting_a_worker(launch, tmp_path):
    result = launch(RECIPE, LOCAL_CACHE_ROOT="", STORAGE_RC="7", NPROC_PER_NODE="4")
    assert result.returncode == 7
    for name in ("exec", "side-effects", "automatic", LOG_DIR):
        assert not (tmp_path / name).exists(), name
