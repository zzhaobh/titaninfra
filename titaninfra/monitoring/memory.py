import functools
import logging
from collections import defaultdict
from collections.abc import Mapping

from titaninfra.monitoring.resources import allocator_snapshot


def optimizer_memory(engine):
    import torch

    container = getattr(getattr(engine, 'optim', None), 'optimizers', None)
    optimizers = getattr(container, 'optimizers', None)
    if optimizers is None:
        return {'available': False, 'reason': 'optimizer container unavailable'}
    parameter_storages, state_storages = {}, {}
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
            for state in optimizer.state.values():
                visit(state, '')
    except Exception as error:
        return {'available': False, 'reason': f'{type(error).__name__}: {error}'}
    state_storage_bytes = 0
    state_storage_by_device = defaultdict(int)
    for (device, _, _), size in state_storages.items():
        state_storage_bytes += size
        state_storage_by_device[device] += size
    return {'available': True, 'scope': 'local optimizer parameter/state storage; no state_dict or gather',
            'parameter_storage_bytes': sum(parameter_storages.values()),
            'state_storage_bytes': state_storage_bytes,
            'state_by_field': dict(fields),
            'state_storage_by_device': dict(state_storage_by_device)}


def install_training_memory_observer(engine, journal):
    if getattr(engine, '_training_memory_observer_installed', False):
        return
    engine._training_memory_observer_installed = True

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

    def wrap(function, name):
        @functools.wraps(function)
        def observed(*args, **kwargs):
            emit(name, 'started', optimizer=True)
            try:
                result = function(*args, **kwargs)
            except BaseException:
                emit(name, 'failed', optimizer=True)
                raise
            emit(name, 'returned', optimizer=True)
            return result
        return observed

    engine.forward_backward = wrap(engine.forward_backward, 'trainer.forward_backward')
    engine.optim_step = wrap(engine.optim_step, 'trainer.optimizer')

    def before_forward(module, args):
        emit('trainer.model_forward', 'started')

    def after_forward(module, args, output):
        emit('trainer.model_forward', 'returned')
        tensors = output if isinstance(output, (tuple, list)) else (output,)
        for tensor in tensors:
            if getattr(tensor, 'requires_grad', False):
                tensor.register_hook(lambda gradient: emit('trainer.model_backward', 'output_gradient'))

    for part in engine.model_parts:
        part.register_forward_pre_hook(before_forward)
        part.register_forward_hook(after_forward)
