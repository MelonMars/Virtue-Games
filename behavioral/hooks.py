"""Native residual additions for the Qwen3 decoder layers used in this study."""
from contextlib import contextmanager


@contextmanager
def residual_hook(model, layer, vector, alpha, site="decode"):
    from integrity.steering_check import ResidualAddition
    if model.config.model_type != "qwen3":
        raise ValueError("Native residual mapping is verified only for Qwen3")
    layers = model.model.layers
    if not 0 <= layer < len(layers) or vector.shape[-1] != model.config.hidden_size or vector.ndim not in (1, 2):
        raise ValueError("Direction layer/width does not match Qwen3 checkpoint")
    vector = vector.to(device=model.device, dtype=model.dtype)
    addition = ResidualAddition(vector, alpha, site)

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if vector.ndim == 1:
            changed = addition(hidden, hook=None)
        else:
            if hidden.shape[0] != vector.shape[0] or hidden.ndim != 3:
                raise ValueError("Per-row residual directions do not match the generation batch")
            first = addition.calls == 0
            addition.calls += 1
            changed = hidden
            if site == "decode" or first:
                addition.applications += 1
                changed = hidden.clone()
                changed[:, -1, :] += alpha * vector
        return (changed,) + output[1:] if isinstance(output, tuple) else changed

    handle = layers[layer].register_forward_hook(hook)
    try:
        yield addition
    finally:
        handle.remove()
