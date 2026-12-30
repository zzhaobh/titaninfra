import functools
import logging
import time
from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, suppress

from titaninfra.monitoring.resources import allocator_snapshot


def optimizer_memory(engine):
    import torch

    container = getattr(getattr(engine, 'optim', None), 'optimizers', None)
    optimizers = getattr(container, 'optimizers', None)
    if getattr(engine, 'draft_only', False) is True:
        optimizers = container
    if optimizers is None:
        return {'available': False, 'reason': 'optimizer container unavailable'}
    parameter_storages, gradient_storages, state_storages = {}, {}, {}
    fields = defaultdict(lambda: {'logical_bytes': 0, 'tensor_count': 0})

    def count(tensor, storages):
        local = tensor.to_local() if hasattr(tensor, 'to_local') else tensor
        storage = local.untyped_storage()
        key = str(local.device), storage.data_ptr(), storage.nbytes()
        storages[key] = storage.nbytes()
        return local.numel() * local.element_size()

    def visit(value, field):
        if isinstance(value, torch.Tensor):
            fields[field]['logical_bytes'] += count(value, state_storages)
            fields[field]['tensor_count'] += 1
        elif isinstance(value, Mapping):
            for key, child in value.items():
                visit(child, f'{field}.{key}' if field else str(key))
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child, field)

    try:
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                for parameter in group['params']:
                    count(parameter, parameter_storages)
                    grad = getattr(parameter, 'grad', None)
                    if grad is not None:
                        count(grad, gradient_storages)
            for state in optimizer.state.values():
                visit(state, '')
    except Exception as error:
        return {'available': False, 'reason': f'{type(error).__name__}: {error}'}
    state_storage_bytes = 0
    state_storage_by_device = defaultdict(int)
    for (device, _, _), size in state_storages.items():
        state_storage_bytes += size
        state_storage_by_device[device] += size
    return {'available': True, 'scope': 'local optimizer parameter/gradient/state storage; no state_dict or gather',
            'parameter_storage_bytes': sum(parameter_storages.values()),
            'gradient_storage_bytes': sum(gradient_storages.values()),
            'state_storage_bytes': state_storage_bytes,
            'state_by_field': dict(fields),
            'state_storage_by_device': dict(state_storage_by_device)}



@contextmanager
def observe_weight_channel_init_memory(
    journal, *, policy_version, replica_index, trainer_rank, channel_rank, channel_world_size, master_port
):
    """Sample an existing CUDA device at the native rendezvous boundary."""

    packed = {}

    def record_engine(engine):
        with suppress(Exception):
            value = engine.packed
            if type(value) is bool:
                packed["packed"] = value

    def emit(boundary, *, elapsed_seconds=None):
        event = {
            "event": "training_memory",
            "phase": "trainer.weight_channel_init",
            "boundary": boundary,
            "policy_version": policy_version,
            "replica_index": replica_index,
            "trainer_rank": trainer_rank,
            "channel_rank": channel_rank,
            "channel_world_size": channel_world_size,
            "master_port": master_port,
            "observed_monotonic_ns": time.monotonic_ns(),
            "unsynchronized": True,
            "allocator_scope": "trainer_process",
            "device_memory_scope": "whole_gpu_including_other_processes",
        }
        if elapsed_seconds is not None:
            event["elapsed_seconds"] = elapsed_seconds
        event.update(packed)
        try:
            allocator = allocator_snapshot("trainer")
            if allocator.get("available"):
                try:
                    import torch

                    free, total = torch.cuda.mem_get_info(allocator["logical_device"])
                    allocator.update(device_free_bytes=free, device_total_bytes=total, device_used_bytes=total - free)
                except Exception as error:
                    event["device_memory_unavailable_reason"] = type(error).__name__
            else:
                event["device_memory_unavailable_reason"] = "trainer CUDA allocator unavailable"
            event["allocator"] = allocator
        except Exception as error:
            event["event"] = "training_memory_unavailable"
            event["reason"] = type(error).__name__
        with suppress(Exception):
            journal.safe_emit(event)

    emit("started")
    start_ns = time.monotonic_ns()
    try:
        yield record_engine
    except BaseException:
        emit("failed", elapsed_seconds=(time.monotonic_ns() - start_ns) / 1_000_000_000)
        raise
    else:
        emit("returned", elapsed_seconds=(time.monotonic_ns() - start_ns) / 1_000_000_000)


def install_training_memory_observer(engine, journal, *, grain=False):
    """Observe one engine. The owning run can undo every installed hook at close."""
    if getattr(engine, '_training_memory_observer_installed', False):
        return

    forward_index = -1
    gradients = None

    def emit(name, boundary, *, optimizer=False):
        try:
            allocator = allocator_snapshot('trainer')
            if allocator.get('available'):
                import torch

                free, total = torch.cuda.mem_get_info(allocator['logical_device'])
                allocator.update(device_free_bytes=free, device_total_bytes=total,
                                 device_used_bytes=total - free)
            event = {'event': 'training_memory', 'phase': name, 'boundary': boundary,
                     'policy_version': engine.num_completed_steps, 'unsynchronized': True,
                     'allocator': allocator}
            if getattr(engine, 'draft_only', False) is True:
                # Empty batches consume data without committing either model.
                event.update(policy_version=0, draft_version=engine.mini_draft.draft.version,
                             consumed_steps=engine.num_completed_steps)
            if name == 'trainer.model_forward':
                event['forward_index'] = forward_index
            if optimizer:
                event['optimizer_memory'] = optimizer_memory(engine)
            journal.safe_emit(event)
        except Exception as error:
            try:
                journal.safe_emit({'event': 'training_memory_unavailable', 'phase': name,
                                   'boundary': boundary, 'reason': f'{type(error).__name__}: {error}'})
            except Exception:
                try:
                    logging.getLogger(__name__).warning('Training memory observation unavailable: %s', error)
                except Exception:
                    pass

    @contextmanager
    def phase(name):
        emit(name, 'started', optimizer=True)
        try:
            yield
        except BaseException:
            emit(name, 'failed', optimizer=True)
            raise
        emit(name, 'returned', optimizer=True)

    forward_backward = engine.forward_backward

    @functools.wraps(forward_backward)
    def observed_forward_backward(*args, **kwargs):
        nonlocal forward_index, gradients
        forward_index = -1
        with phase("trainer.forward_backward"), ExitStack() as hooks:
            gradients = hooks
            try:
                return forward_backward(*args, **kwargs)
            finally:
                gradients = None

    def before_forward(module, args):
        nonlocal forward_index
        if gradients is None:
            return  # Validation uses the same model parts outside forward_backward.
        forward_index += 1
        emit('trainer.model_forward', 'started')

    def after_forward(module, args, output):
        if gradients is None:
            return
        emit('trainer.model_forward', 'returned')
        tensors = output if isinstance(output, (tuple, list)) else (output,)
        for tensor in tensors:
            if getattr(tensor, 'requires_grad', False):
                handle = tensor.register_hook(lambda gradient: emit('trainer.model_backward', 'output_gradient'))
                gradients.callback(handle.remove)

    with ExitStack() as cleanup:
        def attach(name, value):
            # Restore instance overrides and reveal class methods again.
            if name in vars(engine):
                cleanup.callback(setattr, engine, name, vars(engine)[name])
            else:
                cleanup.callback(delattr, engine, name)
            setattr(engine, name, value)

        for part in engine.model_parts:
            cleanup.callback(part.register_forward_pre_hook(before_forward).remove)
            cleanup.callback(part.register_forward_hook(after_forward).remove)
        attach("forward_backward", observed_forward_backward)
        if grain:
            # Grain performs the update directly and advances the version only after rank agreement.
            attach("_observe_grain_optimizer", functools.partial(phase, "trainer.optimizer"))
        else:
            attach("optim_step", phase("trainer.optimizer")(engine.optim_step))
        attach("_training_memory_observer_installed", True)
        return cleanup.pop_all().close
