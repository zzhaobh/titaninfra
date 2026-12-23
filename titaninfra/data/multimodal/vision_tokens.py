"""Vision tokens shared by training and the portable Message encoder."""


def _resolve_vision_token_ids(tokenizer) -> tuple[int, int, int]:
    """Resolve vision_start/image_pad/vision_end IDs or raise ValueError."""
    vocab = tokenizer.get_vocab()
    if "<|media_pad|>" in vocab:
        return vocab["<|media_start|>"], vocab["<|media_pad|>"], vocab["<|media_end|>"]
    if vocab.get("<|unused_200054|>") == 200054:
        return vocab["<|content_image|>"], 200054, vocab["<|end_message|>"]
    try:
        return (
            vocab["<|vision_start|>"],
            vocab["<|image_pad|>"],
            vocab["<|vision_end|>"],
        )
    except KeyError as e:
        raise ValueError(
            f"missing vision token {e}"
        ) from e


def _grid_to_n_tokens(grid_thw: tuple[int, int, int], spatial_merge_size: int) -> int:
    """Return image_pad token count N = grid_t*h*w // merge^2."""
    grid_t, grid_h, grid_w = grid_thw
    return (grid_t * grid_h * grid_w) // (spatial_merge_size * spatial_merge_size)
