"""Family-specific message defaults shared by stream validation and Grain."""

THINKING_2506 = "kimi_vl_thinking_2506"


def message_stream_options(options: dict) -> dict:
    if options.get("family") != THINKING_2506 or options.get("data_type") != "messages":
        return options
    if options.get("sft_mask_mode") == "auto":
        raise ValueError("Thinking-2506 messages require manual masking; auto is unsupported")
    resolved = {"sft_mask_mode": "manual", **options}
    if resolved.get("thinking_scale") is None and resolved.get("message_mask") is None:
        resolved["message_mask"] = {}
    return resolved
