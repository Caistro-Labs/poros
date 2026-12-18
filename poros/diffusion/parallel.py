"""Route independent LoRA adapters through one batched pass of a frozen model."""

from contextlib import ExitStack, contextmanager


def _batched_linear_hooks(layer, names, stack, stats):
    """Use the regular PEFT base path and add one vanilla LoRA per batch row."""
    import torch
    from peft.tuners.lora.layer import Linear
    from torch import nn

    if (
        type(layer) is not Linear
        or len(names) < 2
        or len(set(names)) != len(names)
        or layer._forward_pre_hooks
        or layer._forward_hooks
    ):
        return False
    down = [layer.lora_A[name] for name in names]
    up = [layer.lora_B[name] for name in names]
    weights = down + up
    if any(
        type(m) is not nn.Linear or m.bias is not None or m._forward_hooks or m._forward_pre_hooks
        for m in weights
    ):
        return False
    # Older PEFT versions track DoRA separately from the variant registry.
    variants = getattr(layer, "lora_variant", {})
    dora = getattr(layer, "use_dora", {})
    if any(name in variants or dora.get(name, False) for name in names):
        return False
    if any(
        type(d) is not nn.Identity or d._forward_hooks or d._forward_pre_hooks
        for d in (layer.lora_dropout[name] for name in names)
    ):
        return False
    if len({(a.weight.shape, b.weight.shape) for a, b in zip(down, up, strict=True)}) != 1:
        return False
    if len({(m.weight.dtype, m.weight.device) for m in weights}) != 1:
        return False
    scales = [layer.scaling[name] for name in names]
    if not all(isinstance(s, (int, float)) for s in scales):
        return False
    uniform_scale = all(s == scales[0] for s in scales)
    # PEFT's public mixed-batch sentinel runs just the frozen base for these rows.
    base_names = ["__base__"] * len(names)

    def select(module, args, kwargs):
        supported = (
            len(args) == 1
            and isinstance(args[0], torch.Tensor)
            and args[0].ndim >= 2
            and args[0].shape[0] == len(names)
            and not kwargs
            and not module.disable_adapters
            and not module.merged
            and getattr(module, "cast_input_dtype_enabled", True)
        )
        return args, {**kwargs, "adapter_names": base_names if supported else names}

    def add_delta(module, args, kwargs, result):
        if kwargs["adapter_names"] is not base_names:
            stats["native_layer_calls"] += 1
            return result
        x = args[0]
        x = x.reshape(len(names), -1, x.shape[-1]).to(down[0].weight.dtype)
        a = torch.stack([m.weight for m in down])
        b = torch.stack([m.weight for m in up])
        projected = torch.bmm(x, a.transpose(1, 2))
        delta = torch.bmm(projected, b.transpose(1, 2))
        scale = scales[0] if uniform_scale else delta.new_tensor(scales).view(-1, 1, 1)
        output = result + (delta * scale).reshape_as(result).to(result.dtype)
        stats["batched_layer_calls"] += 1
        return output

    stack.callback(layer.register_forward_pre_hook(select, with_kwargs=True).remove)
    stack.callback(layer.register_forward_hook(add_delta, with_kwargs=True).remove)
    return True


@contextmanager
def route_adapters(model, names, *, batched=False, allow_base=False):
    """Route per-row adapters. Opt-in scopes yield counts of completed layer forwards.

    batched_layer_calls counts two-GEMM contributions. native_layer_calls counts calls
    using PEFT's native forward. Counts include completed checkpoint recomputations.
    Default scopes yield None and do not install accounting hooks. allow_base permits
    PEFT's frozen-base sentinel only in a gradient-disabled native inference batch.
    """
    from peft.tuners.lora import LoraLayer

    required = names
    if allow_base and "__base__" in names:
        import torch

        if batched or torch.is_grad_enabled():
            raise ValueError("Base rows require gradient-disabled native PEFT inference routing")
        required = [name for name in names if name != "__base__"]

    def select(module, args, kwargs):
        return args, {**kwargs, "adapter_names": names}

    stats = {"batched_layer_calls": 0, "native_layer_calls": 0} if batched else None

    def count_native(module, args, output):
        stats["native_layer_calls"] += 1

    found = False
    with ExitStack() as stack:
        for module in model.modules():
            if isinstance(module, LoraLayer):
                found = True
                if any(name not in module.lora_A for name in required):
                    raise ValueError("Every routed adapter must target the same linear layers")
                if batched:
                    if _batched_linear_hooks(module, names, stack, stats):
                        continue
                    stack.callback(module.register_forward_hook(count_native).remove)
                stack.callback(module.register_forward_pre_hook(select, with_kwargs=True).remove)
        if not found:
            raise ValueError("The model has no LoRA layers")
        # Checkpoint recomputation during backward must use the original routing.
        yield stats
