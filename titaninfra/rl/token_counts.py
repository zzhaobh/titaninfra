"""Count shape contract for the single-objective RL policy path."""


def single_objective_count(value, name="global_loss_token_counts"):
    """Read one scalar without synchronizing the device or mutating its receipt.

    TorchTitan 0.5.0 stacks the main and optional MTP counts, so a policy
    batch without embedded MTP carries [1]. Some callers pass a scalar.
    Flattening and taking index zero would hide additional objectives.
    """
    if value.shape == ():
        return value
    if value.shape == (1,):
        return value[0]
    raise ValueError(f"{name} has an unsupported shape {tuple(value.shape)}: expected () or (1,)")
