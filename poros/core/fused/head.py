"""The LM head and next-token cross-entropy, a chunk of rows at a time (fp32, deterministic).

PyTorch's path holds the whole ``[tokens, vocab]`` fp32 logits several times over: the logits, the
shifted copy, ``log_softmax``'s output kept for the backward, and their grads (Qwen2.5-72B, 4,096
tokens: 2.3 GiB each, ~9 GiB at once). Here the forward computes, per chunk of rows, the logits,
their log-sum-exp, the loss terms and -- the grad of a mean cross-entropy being known in closed
form, ``(softmax - onehot) / n`` -- the grad of the hidden states, then frees the chunk; the
backward only scales that grad. Same math in fp32 (the head GEMM, the softmax), summed in another
order than ``F.cross_entropy``; one chunk's logits are live at a time.

``poros.moe`` models (bf16): ``head_loss`` (the fused MoE path's training loss, in every loop)
takes the final norm's output and the LM head and never holds more than one chunk's logits; on
CUDA each chunk's cross-entropy and its grad are one Triton kernel (``ce_kernel``).
``CausalLMLoss`` (any other caller of the model's own loss, e.g. its forward with labels) takes
the logits: transformers' ``ForCausalLMLoss`` upcasts the whole ``[tokens, vocab]`` logits to
fp32 and ``cross_entropy`` keeps its ``log_softmax`` for the backward; with the bf16 logits and
their grad that is ~7 GB at 4,096 tokens of Qwen3-30B-A3B's 151,936-token vocabulary.
``install_loss(model)`` replaces the model's ``loss_function`` (read by its own forward, so by the
sequential loop, and by the block-major driver's head) with ``CausalLMLoss``: the same mean (or
``num_items_in_batch``) cross-entropy of the shifted labels in fp32, a chunk of ``MOE_ROWS`` rows
upcast at a time, its backward ``(softmax - onehot) / n`` per chunk, written in the logits' dtype.
Values differ from ``F.cross_entropy``'s by fp32 rounding (another summation order); every Poros
loop computes it the same way on the same rows.

The torch body of one chunk -- log-sum-exp, the target's term, ``(softmax - onehot)`` masked to
the valid rows, in place -- is ``chunk_ce_``, shared by ``HeadCrossEntropy`` and ``_HeadLoss``.
The chunk sizes, the GEMM (split fp32 or bf16) and where the mean's divisor is applied stay each
caller's own: each is part of its loss's bits.

A soft-capped head (``softcap`` c: the logits are ``c * tanh(l / c)`` before the cross-entropy,
Gemma 2 and 4, the looped decoder of ``poros.moe.inkling2``) takes ``softcap_ce_`` instead: per
chunk z = c * tanh(l / c) in fp32, the cross-entropy of z, and its grad by the chain rule
``(softmax(z) - onehot) * (1 - tanh(l / c)^2)`` with respect to the head's logits l, before the
head's GEMM as above. ``HeadCrossEntropy`` and ``head_loss`` take it with ``softcap=c``; the
Triton cross-entropy (``ce_kernel``) has no cap, so a capped ``head_loss`` takes the torch ops.
Chunks run in a fixed order with no atomics: two runs give the same bits, and every loop calls
the same function, so streamed and resident agree.
"""

from __future__ import annotations

from typing import Any

import torch

CHUNK_ROWS = 1024
MOE_ROWS = 512  # the poros.moe losses' rows per chunk


def chunk_ce_(lc: torch.Tensor, tgt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """One chunk's cross-entropy, in place: fp32 logits ``lc`` [rows, V] become the grad of the
    rows' summed loss terms, ``softmax - onehot`` (zero on rows not ``valid``); returns that sum
    (fp32 scalar) over the valid rows. ``tgt`` holds a class for every row, any for an invalid
    one."""
    lse = torch.logsumexp(lc, dim=-1)
    picked = lc.gather(1, tgt[:, None]).squeeze(1)
    total = torch.where(valid, lse - picked, torch.zeros_like(lse)).sum()
    lc.sub_(lse[:, None]).exp_()  # softmax, in place
    rows = torch.arange(lc.shape[0], device=lc.device)
    lc[rows, tgt] -= 1.0  # one target per row: no index repeats
    lc.mul_(valid[:, None].to(lc.dtype))
    return total


def softcap_ce_(lc: torch.Tensor, tgt: torch.Tensor, valid: torch.Tensor,
                softcap: float) -> torch.Tensor:
    """``chunk_ce_`` of soft-capped logits: fp32 head logits ``lc`` [rows, V] become, in place,
    the grad of the rows' summed loss terms with respect to them -- ``(softmax(z) - onehot) *
    (1 - tanh(l / c)^2)`` with ``z = c * tanh(l / c)`` (zero on rows not ``valid``); returns the
    summed loss terms of ``z`` over the valid rows. ``z`` is formed as the model's own cap forms
    it (divide, tanh, multiply). Holds one more [rows, V] fp32 tensor (the tanh) while it runs."""
    th = torch.tanh(lc.div_(softcap))
    torch.mul(th, softcap, out=lc)  # z
    total = chunk_ce_(lc, tgt, valid)
    lc.mul_(th.mul_(th).neg_().add_(1.0))  # d z / d l = 1 - tanh^2
    del th
    return total


def _mm_f32(a: torch.Tensor, b: torch.Tensor, split: bool) -> torch.Tensor:
    """a @ b in fp32 for fp32 ``a``. With ``split`` (``b`` bf16, exactly the fp32 weight's values):
    ``a`` as a bf16 head plus a bf16 tail, two bf16 GEMMs summed in fp32 -- every product exact
    but for ``a``'s bits past 16 (2^-17 relative), at bf16 GEMM speed."""
    if not split:
        return a @ b
    hi = a.to(torch.bfloat16)
    lo = (a - hi.float()).to(torch.bfloat16)
    out = torch.mm(lo, b, out_dtype=torch.float32)
    return out.add_(torch.mm(hi, b, out_dtype=torch.float32))


class HeadCrossEntropy(torch.autograd.Function):
    """mean over the target tokens of ``-log softmax(h @ W^T)[next token]``.

    ``h`` [B, S, H] fp32 (the head's input), ``W`` [V, H] fp32, or bf16 when the fp32 weight's
    values are exactly bf16 ones (a compact head: see ``_mm_f32``), ``labels`` [B, S] with -100
    for no target; the target of position s is ``labels[:, s + 1]`` (HF's causal-LM shift).
    ``softcap``: the logits are soft-capped first (``softcap_ce_``); None, as they come.
    """

    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, W: torch.Tensor, labels: torch.Tensor,
                softcap: float | None = None) -> torch.Tensor:
        B, S, H = h.shape
        target = torch.full((B, S), -100, dtype=torch.long, device=h.device)
        target[:, :-1] = labels[:, 1:]
        h2 = h.reshape(B * S, H)
        t2 = target.reshape(B * S)
        valid = t2 != -100
        n = valid.sum()
        loss = torch.zeros((), dtype=torch.float32, device=h.device)
        grad = torch.empty_like(h2)
        split = W.dtype == torch.bfloat16
        for r0 in range(0, B * S, CHUNK_ROWS):
            hc = h2[r0:r0 + CHUNK_ROWS]
            tc = t2[r0:r0 + CHUNK_ROWS]
            vc = valid[r0:r0 + CHUNK_ROWS]
            logits = _mm_f32(hc, W.t(), split)  # [rows, V] fp32
            if softcap is None:
                loss += chunk_ce_(logits, tc.clamp(min=0), vc)
            else:
                loss += softcap_ce_(logits, tc.clamp(min=0), vc, softcap)
            grad[r0:r0 + CHUNK_ROWS] = _mm_f32(logits, W, split)
            del logits
        # no target at all: the uncapped head's 0, as it always gave; a capped one's NaN, as the
        # full logits' mean cross-entropy it stands in for gives (a step check stops on it)
        denom = (n if softcap is not None else n.clamp(min=1)).to(torch.float32)
        grad.div_(denom)
        ctx.save_for_backward(grad)
        ctx.shape = h.shape
        return loss / denom

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        (grad,) = ctx.saved_tensors
        return (grad * go).view(ctx.shape), None, None, None


class _ChunkedCrossEntropy(torch.autograd.Function):
    """sum over rows i with target[i] != ignore of lse(logits[i]) - logits[i, target[i]] (fp32),
    divided by ``denom``."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, target: torch.Tensor, denom: torch.Tensor,
                ignore_index: int) -> torch.Tensor:
        valid = target != ignore_index
        tgt = torch.where(valid, target, torch.zeros_like(target))
        total = torch.zeros((), dtype=torch.float32, device=logits.device)
        for r0 in range(0, logits.shape[0], MOE_ROWS):
            lc = logits[r0:r0 + MOE_ROWS].float()
            lse = torch.logsumexp(lc, dim=-1)
            picked = lc.gather(1, tgt[r0:r0 + MOE_ROWS, None]).squeeze(1)
            total += torch.where(valid[r0:r0 + MOE_ROWS], lse - picked,
                                 torch.zeros_like(lse)).sum()
        ctx.save_for_backward(logits, tgt, valid, denom)
        return total / denom

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        logits, tgt, valid, denom = ctx.saved_tensors
        scale = grad_out / denom
        grad = torch.empty_like(logits)
        for r0 in range(0, logits.shape[0], MOE_ROWS):
            p = torch.softmax(logits[r0:r0 + MOE_ROWS].float(), dim=-1)
            rows = torch.arange(p.shape[0], device=p.device)
            p[rows, tgt[r0:r0 + MOE_ROWS]] -= 1.0  # one target per row: no index repeats
            p.mul_((valid[r0:r0 + MOE_ROWS, None] * scale).to(p.dtype))
            grad[r0:r0 + MOE_ROWS] = p.to(grad.dtype)
        return grad, None, None, None


def CausalLMLoss(logits: torch.Tensor, labels: torch.Tensor, vocab_size: int,
                 num_items_in_batch: torch.Tensor | int | None = None, ignore_index: int = -100,
                 shift_labels: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
    """``ForCausalLMLoss``'s signature and semantics: labels shifted left one place (-100 past
    the end), mean over the targets -- or their sum over ``num_items_in_batch``."""
    if shift_labels is None:
        labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:]
    target = shift_labels.reshape(-1).to(logits.device)
    flat = logits.reshape(-1, vocab_size)
    if num_items_in_batch is None:
        denom = (target != ignore_index).sum().to(torch.float32)
    else:
        denom = torch.as_tensor(num_items_in_batch, device=logits.device).to(torch.float32)
    return _ChunkedCrossEntropy.apply(flat, target, denom, ignore_index)


def install_loss(model: torch.nn.Module) -> None:
    """The model's loss becomes ``CausalLMLoss`` (its forward and the block-major head)."""
    model.loss_function = CausalLMLoss


def uninstall_loss(model: torch.nn.Module) -> None:
    """The model's own loss again (``install_loss`` undone). transformers keeps a set loss in
    ``_loss_function`` (its ``loss_function`` property); a plain module, as an attribute."""
    if vars(model).get("_loss_function") is CausalLMLoss:
        del model._loss_function
    elif vars(model).get("loss_function") is CausalLMLoss:
        del model.loss_function


class _HeadLoss(torch.autograd.Function):
    """``CausalLMLoss`` of ``h @ W^T`` (``h`` [rows, H] the final norm's output, ``W`` [V, H] the
    frozen LM head), a chunk of rows at a time: no [rows, vocab] logits beyond one chunk's. Each
    chunk's logits are the head's own (the bf16 GEMM), their loss terms as ``CausalLMLoss``
    takes them, and -- the grad of the cross-entropy being ``(softmax - onehot)`` -- its rows'
    ``(softmax - onehot) @ W`` (the bf16 GEMM), kept in fp32; the backward scales that by the
    loss's grad over ``denom``. ``softcap``: each chunk's logits are widened to fp32 and
    soft-capped first (``softcap_ce_``), with the torch ops."""

    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, weight: torch.Tensor, target: torch.Tensor,
                denom: torch.Tensor, ignore_index: int,
                softcap: float | None = None) -> torch.Tensor:
        valid = target != ignore_index
        tgt = torch.where(valid, target, torch.zeros_like(target))
        total = torch.zeros((), dtype=torch.float32, device=h.device)
        grad = torch.empty(h.shape, dtype=torch.float32, device=h.device)
        fused = h.is_cuda and softcap is None and _fused_ce()
        g = None
        for r0 in range(0, h.shape[0], MOE_ROWS):
            hc = h[r0:r0 + MOE_ROWS]
            vc = valid[r0:r0 + MOE_ROWS]
            tc = tgt[r0:r0 + MOE_ROWS]
            if fused:  # one kernel for the cross-entropy and its grad (ce_kernel)
                from poros.core.fused import ce_kernel

                logits = torch.nn.functional.linear(hc, weight)
                if g is None or g.shape != logits.shape:
                    g = torch.empty_like(logits)
                total += ce_kernel.cross_entropy_rows(logits, tc, vc, g).sum()
                del logits
                grad[r0:r0 + MOE_ROWS] = (g @ weight).float()
                continue
            lc = torch.nn.functional.linear(hc, weight).float()
            if softcap is None:
                total += chunk_ce_(lc, tc, vc)
            else:
                total += softcap_ce_(lc, tc, vc, softcap)
            grad[r0:r0 + MOE_ROWS] = (lc.to(h.dtype) @ weight).float()
            del lc
        ctx.save_for_backward(grad, denom)
        ctx.dtype = h.dtype
        return total / denom

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        grad, denom = ctx.saved_tensors
        return (grad * (grad_out / denom)).to(ctx.dtype), None, None, None, None, None


def _fused_ce() -> bool:
    """The Triton cross-entropy (ce_kernel) where Triton is installed, else the torch ops
    (another rounding of the same loss: a CPU run, or a test of the torch path)."""
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def head_loss(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor,
              ignore_index: int = -100, softcap: float | None = None) -> torch.Tensor:
    """The causal-LM loss of the LM head ``weight`` over the final norm's output ``hidden``
    [B, S, H] and ``labels`` [B, S] (shifted left one place, mean over the targets), without the
    [tokens, vocab] logits (``_HeadLoss``); ``softcap``: of the soft-capped logits."""
    labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    target = labels.reshape(-1).to(hidden.device)
    denom = (target != ignore_index).sum().to(torch.float32)
    return _HeadLoss.apply(hidden.reshape(-1, hidden.shape[-1]), weight, target, denom,
                           ignore_index, softcap)


class HeadTokenLogprobs(torch.autograd.Function):
    """``log softmax(c * tanh(h @ W^T / c))[target]`` per row (``softcap`` None: of the logits as
    they come), a chunk of ``MOE_ROWS`` rows at a time: ``poros.Run``'s per-token log
    probabilities for a head whose loss runs in chunks (``DeviceHead.softcap_loss``), never the
    [rows, vocab] logits beyond one chunk's. ``h`` [N, H], ``W`` [V, H], ``target`` [N] (-100:
    no target, log probability 0). ``dense``: the dense fused head's GEMM (fp32 ``h``, ``W``
    fp32 or exactly-bf16: ``_mm_f32``); else the MoE head's (``linear`` in ``h``'s dtype, then
    fp32). The backward recomputes each chunk's logits (one more head GEMM) and gives
    ``(onehot - softmax(z)) * (1 - tanh^2) * grad`` through the head, in the same fixed order:
    no atomics, the same bits run to run."""

    @staticmethod
    def _logits(hc: torch.Tensor, W: torch.Tensor, dense: bool) -> torch.Tensor:
        if dense:
            return _mm_f32(hc, W.t(), W.dtype == torch.bfloat16)
        return torch.nn.functional.linear(hc, W).float()

    @staticmethod
    def _capped(lc: torch.Tensor, softcap: float | None):
        if softcap is None:
            return lc, None
        th = torch.tanh(lc.div_(softcap))
        return torch.mul(th, softcap, out=lc), th

    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, W: torch.Tensor, target: torch.Tensor,
                softcap: float | None, dense: bool) -> torch.Tensor:
        valid = target != -100
        tgt = torch.where(valid, target, torch.zeros_like(target))
        out = torch.zeros(h.shape[0], dtype=torch.float32, device=h.device)
        for r0 in range(0, h.shape[0], MOE_ROWS):
            z, _ = HeadTokenLogprobs._capped(
                HeadTokenLogprobs._logits(h[r0:r0 + MOE_ROWS], W, dense), softcap)
            # log_softmax's way: shifted by the row's maximum first, so a huge logit keeps the
            # answer (two equal logits of 2**26 give -log 2, not the 0 an unshifted sum rounds to)
            z.sub_(z.amax(dim=-1, keepdim=True))
            lse = torch.logsumexp(z, dim=-1)
            picked = z.gather(1, tgt[r0:r0 + MOE_ROWS, None]).squeeze(1)
            out[r0:r0 + MOE_ROWS] = torch.where(valid[r0:r0 + MOE_ROWS], picked - lse,
                                                torch.zeros_like(lse))
            del z
        ctx.save_for_backward(h, W, tgt, valid)
        ctx.softcap, ctx.dense = softcap, dense
        return out

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):  # type: ignore[override]
        h, W, tgt, valid = ctx.saved_tensors
        grad = torch.empty(h.shape, dtype=torch.float32, device=h.device)
        split = ctx.dense and W.dtype == torch.bfloat16
        for r0 in range(0, h.shape[0], MOE_ROWS):
            z, th = HeadTokenLogprobs._capped(
                HeadTokenLogprobs._logits(h[r0:r0 + MOE_ROWS], W, ctx.dense), ctx.softcap)
            gc = go[r0:r0 + MOE_ROWS].float()  # an ignored row: exact zero, whatever comes in
            g = torch.where(valid[r0:r0 + MOE_ROWS], gc, torch.zeros_like(gc))
            z.sub_(z.amax(dim=-1, keepdim=True))  # the forward's shifted values
            lse = torch.logsumexp(z, dim=-1)
            z.sub_(lse[:, None]).exp_().mul_(-g[:, None])  # -softmax * grad
            rows = torch.arange(z.shape[0], device=z.device)
            z[rows, tgt[r0:r0 + MOE_ROWS]] += g  # one target per row: no index repeats
            if th is not None:
                z.mul_(th.mul_(th).neg_().add_(1.0))
            if ctx.dense:
                grad[r0:r0 + MOE_ROWS] = _mm_f32(z, W, split)
            else:
                grad[r0:r0 + MOE_ROWS] = (z.to(h.dtype) @ W).float()
            del z, th
        return grad.to(h.dtype), None, None, None, None


def head_token_logprobs(hidden: torch.Tensor, weight: torch.Tensor, target: torch.Tensor,
                        softcap: float | None = None, dense: bool = False) -> torch.Tensor:
    """``HeadTokenLogprobs`` of ``hidden`` [B, T, H] (the final norm's output) and ``target``
    [B, T] (the token each position predicts; -100 none): [B, T] fp32 log probabilities."""
    B, T, H = hidden.shape
    out = HeadTokenLogprobs.apply(hidden.reshape(B * T, H), weight,
                                  target.reshape(B * T).to(hidden.device), softcap, dense)
    return out.view(B, T)
