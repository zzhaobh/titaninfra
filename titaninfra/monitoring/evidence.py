import hashlib
import json
import os
import socket
from collections import Counter
from contextlib import suppress
from pathlib import Path


class CheckpointEvidence:
    def __init__(self, output):
        self.output = output
        self.active = True
        directory = output.worker_state.parent if hasattr(output, 'worker_state') else output.directory
        self.path = directory / 'checkpoint-events.jsonl'
        self.summary = {'event_count': 0, 'last_stage': None, 'last_operation': None,
                        'observer_failures': 0, 'recorder_failures': 0, 'structured_observer_failures': 0,
                        'durability_claim': False, 'journal': str(self.path)}
        output.state.update(host=socket.gethostname(), pid=os.getpid(),
                            resource_journal=str(output.monitor.path) if output.monitor is not None else None)
        output.state['checkpoint_events'] = self.summary

    def write(self, event):
        with self.path.open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')

    def __call__(self, event):
        if not self.active:
            return
        output = self.output
        identity = output.identity
        monitor = output.monitor
        payload = {'task': identity.task, 'run_id': identity.run_id, 'attempt': identity.attempt,
                   'config_digest': identity.config_digest, 'host': socket.gethostname(),
                   'pid': os.getpid(), 'rank': output.state.get('rank'), 'role': output.state.get('role'),
                   'resource_journal': str(monitor.path) if monitor is not None else None,
                   'resolved_config_sha256': output.state.get('resolved_config_sha256'),
                   'log_type_name': f'checkpoint_{event.operation}_{event.stage}',
                   'operation': event.operation, 'stage': event.stage, 'path': event.path,
                   'requested_step': event.step, 'elapsed_seconds': event.elapsed_seconds,
                   'error_type': type(event.error).__name__ if getattr(event, 'error', None) else None,
                   'durability_claim': False}
        self.summary.update(event_count=self.summary['event_count'] + 1,
                            last_stage=event.stage, last_operation=event.operation)
        try:
            self.write(payload)
            output.persist()
        except BaseException:
            self.record_failure('recorder')
            raise

    def record_failure(self, source):
        self.summary['observer_failures'] += 1
        self.summary[f'{source}_failures'] += 1
        try:
            self.output.persist()
        except BaseException:
            pass

    def deactivate(self):
        self.active = False


def _names_summary(names):
    names = sorted(names)
    return {'count': len(names), 'sha256': hashlib.sha256(json.dumps(names).encode()).hexdigest(),
            'names': names[:20], 'names_truncated': len(names) > 20}


def model_snapshot(model_parts, *, optimizer, parallelism):
    names = {'trainable': [], 'frozen': [], 'optimizer_lr_zero': []}
    zero = set()
    if optimizer is not None:
        for optim in optimizer:
            for group in optim.param_groups:
                if group.get('lr') == 0:
                    zero.update(id(p) for p in group['params'])
    placements = Counter()
    for part_index, part in enumerate(model_parts):
        for name, param in part.named_parameters():
            label = f'{part_index}:{name}'
            names['trainable' if param.requires_grad else 'frozen'].append(label)
            if id(param) in zero:
                names['optimizer_lr_zero'].append(label)
            mesh = getattr(param, 'device_mesh', None)
            axes = tuple(getattr(mesh, 'mesh_dim_names', ()) or ())
            shape = tuple(getattr(mesh, 'shape', ()) or ())
            layout = tuple(str(p) for p in getattr(param, 'placements', ('local',)))
            placements[(axes, shape, layout)] += 1
    mesh = {'available': parallelism is not None}
    if parallelism is not None:
        mesh['degrees'] = {name: getattr(parallelism, name) for name in
                           ('dp_shard', 'dp_replicate', 'ep', 'tp', 'cp', 'pp')
                           if isinstance(getattr(parallelism, name, None), int)}
    return {'parameters': {k: _names_summary(v) for k, v in names.items()}, 'mesh': mesh,
            'placements': [{'mesh_axes': list(axes), 'mesh_shape': list(shape),
                            'placements': list(layout), 'parameter_count': count}
                           for (axes, shape, layout), count in sorted(placements.items())],
            'scope': 'local named parameters; requires_grad and lr-zero reported separately; no tensor values'}


def _rank_placement(context):
    """Observe existing trainer state locally. Missing facts stay null for the verifier."""
    import torch

    meshes = dict.fromkeys(("dp", "dp_replicate", "dp_shard", "ep"))
    placement = {
        "host": socket.gethostname(),
        "global_rank": None,
        "visible_device_index": None,
        "gpu_uuid": None,
        "meshes": meshes,
    }
    # Keep independent observations available even during worker teardown.
    with suppress(Exception):
        if torch.distributed.is_initialized():
            placement["global_rank"] = int(torch.distributed.get_rank())
    with suppress(Exception):
        if torch.cuda.is_initialized():
            index = int(torch.cuda.current_device())
            placement["visible_device_index"] = index
            uuid = getattr(torch.cuda.get_device_properties(index), "uuid", None)
            if uuid is not None:
                placement["gpu_uuid"] = str(uuid)

    # TorchTitan's get_optional_mesh can build process groups lazily. Inspect
    # only already materialized slices, including genuine singleton axes.
    for axis in meshes:
        with suppress(Exception):
            mesh = context._single_axis_meshes[axis]
            (coordinate,) = mesh.get_coordinate()
            meshes[axis] = {"ranks": [int(rank) for rank in mesh.mesh.tolist()], "coordinate": int(coordinate)}
    return placement


def bind_training_memory(output, engine, *, grain=False):
    """Attach optional boundary observations without changing the checkpoint observer."""
    if output.monitor is None or not getattr(getattr(output, "monitor_config", None), "training_memory", False):
        return
    from titaninfra.monitoring.memory import install_training_memory_observer

    if grain:
        close = install_training_memory_observer(engine, output.monitor, grain=True)
    else:
        close = install_training_memory_observer(engine, output.monitor)
    if close is not None and hasattr(output, "stack"):
        output.stack.callback(close)


def bind_engine_evidence(output, engine, *, grain=False):
    from titaninfra.monitoring.compiler import bind_compiler_seed

    bind_compiler_seed(output, engine)
    directory = output.worker_state.parent if hasattr(output, 'worker_state') else output.directory
    snapshot = model_snapshot(engine.model_parts, optimizer=getattr(getattr(engine, 'optim', None), 'optimizers', None),
                              parallelism=getattr(engine, 'parallelism_context', None))
    identity = output.identity
    snapshot.update(task=identity.task, run_id=identity.run_id, attempt=identity.attempt,
                    config_digest=identity.config_digest, host=socket.gethostname(),
                    rank=output.state.get('rank'), role=output.state.get('role'))
    if identity.task == "rl" and snapshot["role"] == "trainer":
        snapshot["rank_placement"] = _rank_placement(getattr(engine, "parallelism_context", None))
    path = Path(directory) / 'model-snapshot.json'
    path.write_text(json.dumps(snapshot, indent=2) + '\n')
    output.state['model_snapshot'] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if not hasattr(output, 'checkpoint_evidence'):
        output.checkpoint_evidence = CheckpointEvidence(output)
    engine.checkpointer.event_observer = output.observe_checkpoint
    bind_training_memory(output, engine, grain=grain)
    output.persist()
