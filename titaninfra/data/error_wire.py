"""Transfer Python exceptions between worker processes for split data stages."""

from __future__ import annotations

import importlib
import pickle


def _notes(exc: BaseException) -> tuple[str, ...]:
    return tuple(getattr(exc, "__notes__", ()))


def _restore_notes(exc: BaseException, notes: tuple[str, ...]) -> BaseException:
    if notes:
        current = list(getattr(exc, "__notes__", ()))
        for note in notes:
            if note not in current:
                exc.add_note(note)
                current.append(note)
    return exc


def pack_error(exc: BaseException) -> tuple:
    """Serialize an exception into a picklable tuple without losing its type."""
    from titaninfra.data.sft.capabilities import EmptyAssistantError

    notes = _notes(exc)
    if isinstance(exc, EmptyAssistantError):
        return (
            "empty_assistant",
            (exc.family, list(exc.skipped_block_types), exc.sample_repr, notes),
        )
    try:
        blob = pickle.dumps(exc)
        pickle.loads(blob)
        return ("pickled", (blob, notes))
    except Exception:
        pass
    try:
        attrs = {key: value for key, value in exc.__dict__.items() if key != "__notes__"}
        blob = pickle.dumps((exc.args, attrs))
        return (
            "state",
            (type(exc).__module__, type(exc).__qualname__, blob, notes),
        )
    except Exception:
        return (
            "text",
            (f"{type(exc).__module__}.{type(exc).__qualname__}", str(exc), notes),
        )


def _resolve_class(module: str, qualname: str) -> type[BaseException]:
    obj: object = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not (isinstance(obj, type) and issubclass(obj, BaseException)):
        raise TypeError(f"not an exception class: {module}.{qualname}")
    return obj


def unpack_error(payload: tuple) -> BaseException:
    """Rebuild an exception created by ``pack_error``."""
    from titaninfra.data.sft.capabilities import EmptyAssistantError

    kind, data = payload
    if kind == "empty_assistant":
        family, skipped, sample_repr, notes = data
        exc: BaseException = EmptyAssistantError(family, skipped, sample_repr)
    elif kind == "pickled":
        blob, notes = data
        exc = pickle.loads(blob)
    elif kind == "state":
        module, qualname, blob, notes = data
        try:
            cls = _resolve_class(module, qualname)
            args, attrs = pickle.loads(blob)
            rebuilt = cls.__new__(cls)
            BaseException.__init__(rebuilt, *args)
            rebuilt.__dict__.update(attrs)
            exc = rebuilt
        except Exception:
            exc = RuntimeError(f"{module}.{qualname}: unpicklable remote exception")
    elif kind == "text":
        name, text, notes = data
        exc = RuntimeError(f"{name}: {text}")
    else:
        raise ValueError(f"unknown packed error kind: {kind!r}")
    return _restore_notes(exc, notes)


__all__ = ["pack_error", "unpack_error"]
