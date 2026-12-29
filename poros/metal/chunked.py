"""Attention and the loss a chunk at a time, for long rows on a Mac (``poros.metal.longrow``
decides when; this computes).

Attention (``attention_forward``, registered with transformers' attention interface as
``NAME``): ``C`` queries at a time against the keys they may see, keeping only the output; the
backward computes each chunk again with gradients for q, k and v. The same operations as each
family's eager attention, in its order -- k and v repeated over each query group, ``q k^T x
scaling``, the tanh soft cap where the call gives one, the additive mask of ``0`` and the dtype's
lowest value, the softmax in fp32 cast back, then ``v`` -- on ``C x keys`` scores instead of
``T x T``. The mask is built a chunk at a time from indices (causal, the layer's sliding window,
the row's padding), never as a dense ``T x T`` tensor: ``mask_function`` (registered as the
attention's mask interface) hands attention the 2-D padding mask, after checking that the mask
the model asked for is that pattern. A call it does not compute -- dropout in training, a
non-causal or cached call, a mask of another pattern, keyword arguments it does not know -- goes
to the family's own eager attention, with the dense mask that one takes.

The loss (``logprobs``, and ``chunked_loss`` and ``run_logprobs`` on it): log p(target) of each
position from the head's logits a span of ``CHUNK_ROWS`` vocabulary entries and ``R`` rows at a
time, never ``T x vocab``; every recipe's loss (SFT, DPO and the rest, through poros.Run) is a
function of those. The forward keeps a running log-sum-exp per row and
each row's target logit; the backward computes each tile again and multiplies its softmax less
the target into the head's rows. Gemma's final soft cap (``cap x tanh(z / cap)``) is applied to
each tile as the plain loss applies it.

Neither keeps anything between calls; both give the same values on a rerun of the same inputs.
They round differently from the whole computation (other summation orders): the tests say by how
much.
"""

from __future__ import annotations

import sys
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from poros.metal.longrow import Decision

NAME = "poros_mac_chunked"
IGNORE = -100
_KNOWN = frozenset({"sliding_window", "softcap", "position_ids", "cache_position",
                    "output_attentions", "use_cache"})


# -- attention ----------------------------------------------------------------------------------


def _repeat(x: torch.Tensor, n: int) -> torch.Tensor:
    """transformers' repeat_kv: [B, Hkv, S, D] -> [B, Hkv * n, S, D]."""
    if n == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n, s, d).reshape(b, h * n, s, d)


def _allowed(a: int, b: int, lo: int, hi: int, window: Optional[int],
             pad: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
    """[B or 1, 1, b - a, hi - lo]: which keys queries a..b-1 may see."""
    i = torch.arange(a, b, device=device)[:, None]
    j = torch.arange(lo, hi, device=device)[None, :]
    ok = j <= i
    if window:
        ok = ok & (j > i - window)
    ok = ok[None, None]
    if pad is not None:
        ok = ok & pad[:, None, None, lo:hi]
    return ok


def _chunk(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ok: torch.Tensor, n_rep: int,
           scaling: float, softcap: Optional[float]) -> torch.Tensor:
    """Eager attention's operations on one chunk of queries (k and v: the chunk's keys)."""
    k, v = _repeat(k, n_rep), _repeat(v, n_rep)
    s = torch.matmul(q, k.transpose(2, 3)) * scaling
    if softcap is not None:
        s = s / softcap
        s = torch.tanh(s)
        s = s * softcap
    low = torch.finfo(q.dtype).min
    s = s + torch.where(ok, torch.zeros((), dtype=q.dtype, device=q.device),
                        torch.full((), low, dtype=q.dtype, device=q.device))
    p = F.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(p, v)


def _spans(t: int, c: int, window: Optional[int], pad: Optional[torch.Tensor],
           device: torch.device) -> list[tuple[int, int, int, int]]:
    """(first query, end query, first key, end key) of each chunk. A chunk's keys run from the
    first its first query may see to its last query. Where a row may see none of those (padding),
    eager's softmax over all-masked scores is uniform over every key, so that chunk takes every
    key, as eager does."""
    out = []
    for a in range(0, t, c):
        b = min(a + c, t)
        lo = max(0, a - window + 1) if window else 0
        if pad is not None and not bool(_allowed(a, b, lo, b, window, pad, device).any(-1).all()):
            lo, b_keys = 0, t
        else:
            b_keys = b
        out.append((a, b, lo, b_keys))
    return out


class _ChunkedAttention(torch.autograd.Function):
    """q [B, H, T, D], k and v [B, Hkv, T, D] -> [B, H, T, Dv]; keeps q, k and v only."""

    @staticmethod
    def forward(ctx, q, k, v, pad, scaling, softcap, window, queries):
        n_rep = q.shape[1] // k.shape[1]
        spans = _spans(q.shape[2], queries, window, pad, q.device)
        out = q.new_empty(*q.shape[:3], v.shape[-1])
        for a, b, lo, hi in spans:
            ok = _allowed(a, b, lo, hi, window, pad, q.device)
            out[:, :, a:b] = _chunk(q[:, :, a:b], k[:, :, lo:hi], v[:, :, lo:hi], ok, n_rep,
                                    scaling, softcap)
        ctx.save_for_backward(q, k, v)
        ctx.pad, ctx.spans, ctx.args = pad, spans, (n_rep, scaling, softcap, window)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v = ctx.saved_tensors
        n_rep, scaling, softcap, window = ctx.args
        dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
        with torch.enable_grad():
            for a, b, lo, hi in ctx.spans:
                qc = q[:, :, a:b].detach().requires_grad_(True)
                kc = k[:, :, lo:hi].detach().requires_grad_(True)
                vc = v[:, :, lo:hi].detach().requires_grad_(True)
                ok = _allowed(a, b, lo, hi, window, ctx.pad, q.device)
                out = _chunk(qc, kc, vc, ok, n_rep, scaling, softcap)
                gq, gk, gv = torch.autograd.grad(out, (qc, kc, vc), grad[:, :, a:b])
                dq[:, :, a:b] = gq
                dk[:, :, lo:hi] += gk
                dv[:, :, lo:hi] += gv
        return dq, dk, dv, None, None, None, None, None


def _eager_of(module: torch.nn.Module) -> Any:
    """The family's own eager attention function, from the module that defines the layer."""
    return getattr(sys.modules[type(module).__module__], "eager_attention_forward")


def dense_mask(pad: Optional[torch.Tensor], t: int, window: Optional[int],
               dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """The additive [B, 1, T, T] mask eager attention takes, from the index form (the fallback)."""
    ok = _allowed(0, t, 0, t, window, pad, device)
    return torch.where(ok, torch.zeros((), dtype=dtype, device=device),
                       torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device))


def _index_form(mask: Any) -> bool:
    return mask is None or (isinstance(mask, torch.Tensor) and mask.dim() == 2
                            and mask.dtype == torch.bool)


STATE = "_poros_long_rows"  # the attribute route_attention sets on a routed model's attention


class _Routed:
    """What a routed model's attention modules read and write: its query chunk size, the calls
    that went to eager anyway (counted, and each reason recorded once), and a weak reference to
    the trainer whose record they go to, so a dropped trainer is collected with its model.
    One per routed model, held by its attention modules; ``_unroute_attention`` takes it off."""

    def __init__(self, queries: int, trainer: Any = None, record: Optional[dict] = None):
        import weakref

        self.queries, self.fallbacks, self.said = queries, 0, set()
        self.record = dict(record or {})
        self._trainer = weakref.ref(trainer) if trainer is not None else None

    def fell_back(self, why: str) -> None:
        """A call this model's record says chunked ran eager: count it, record ``why`` once."""
        self.fallbacks += 1
        if why in self.said:
            return
        self.said.add(why)
        trainer = self._trainer() if self._trainer is not None else None
        if trainer is not None:
            self.record.setdefault("attention_fallbacks", []).append(why)
            trainer.compute.note(mac_long_rows=dict(self.record))


def attention_forward(module: torch.nn.Module, query: torch.Tensor, key: torch.Tensor,
                      value: torch.Tensor, attention_mask: Any, dropout: float = 0.0,
                      scaling: Optional[float] = None, sliding_window: Optional[int] = None,
                      softcap: Optional[float] = None, **kwargs: Any) -> tuple[torch.Tensor, None]:
    """transformers' attention-function signature; ``[B, S, H, D]`` and no weights."""
    state = getattr(module, STATE, None)
    queries = state.queries if state is not None else 0
    causal = kwargs.pop("is_causal", None)
    causal = getattr(module, "is_causal", True) if causal is None else causal
    t = query.shape[2]
    ours = (queries > 0 and _index_form(attention_mask) and causal and query.dim() == 4
            and key.shape[2] == t == value.shape[2] and not (dropout and module.training)
            and not set(kwargs) - _KNOWN and not kwargs.get("output_attentions"))
    if scaling is None:
        scaling = getattr(module, "scaling", None) or module.head_dim ** -0.5
    if not ours:
        if queries > 0:  # the run's record says chunked: this call ran eager, and says why
            state.fell_back("dropout in training" if dropout and module.training
                            else "a mask the chunked attention does not take"
                            if not _index_form(attention_mask)
                            else "a non-causal call" if not causal
                            else "a cached call" if key.shape[2] != t
                            else "arguments the chunked attention does not take")
        kv = key.shape[2]
        if attention_mask is None and causal and query.dim() == 4 and kv == t:
            attention_mask = dense_mask(None, t, sliding_window, query.dtype, query.device)
        elif _index_form(attention_mask) and attention_mask is not None:
            if causal and kv == t:  # what the index form stands for: causal, window, padding
                attention_mask = dense_mask(attention_mask, t, sliding_window, query.dtype,
                                            query.device)
            else:  # a non-causal or cached call: the padding alone
                low = torch.finfo(query.dtype).min
                pad = attention_mask[:, None, None, :kv]  # the keys: the first kv columns
                attention_mask = torch.where(
                    pad, torch.zeros((), dtype=query.dtype, device=query.device),
                    torch.full((), low, dtype=query.dtype, device=query.device))
        # no mask on a non-causal or cached call stays none: what the call came with
        return _eager_of(module)(module, query, key, value, attention_mask, dropout=dropout,
                                 scaling=scaling, sliding_window=sliding_window, softcap=softcap,
                                 **kwargs)
    out = _ChunkedAttention.apply(query, key, value, attention_mask, scaling, softcap,
                                  sliding_window, min(queries, t))
    return out.transpose(1, 2).contiguous(), None




def mask_function(batch_size: int, q_length: int, kv_length: int, q_offset: int = 0,
                  kv_offset: int = 0, mask_function: Any = None, attention_mask: Any = None,
                  local_size: Optional[int] = None, **kwargs: Any) -> Any:
    """The mask the model asks for, in the form ``attention_forward`` reads: None (no padding) or
    the 2-D padding mask, once checked at every row that the pattern asked for is causal (with
    ``local_size`` as its window) and that padding. Any other pattern: eager's own dense mask."""
    from transformers.masking_utils import eager_mask

    args = dict(batch_size=batch_size, q_length=q_length, kv_length=kv_length, q_offset=q_offset,
                kv_offset=kv_offset, mask_function=mask_function, attention_mask=attention_mask,
                local_size=local_size, **kwargs)
    pad = attention_mask
    if pad is not None and (not isinstance(pad, torch.Tensor) or pad.dim() != 2):
        return eager_mask(**args)
    if q_offset or kv_offset or q_length != kv_length or mask_function is None:
        return eager_mask(**args)
    device = torch.device(kwargs.get("device") or (pad.device if pad is not None else "cpu"))
    if pad is not None:
        pad = pad[:, :kv_length].to(torch.bool)
        if bool(pad.all()):
            pad = None
    if not _agrees(mask_function, pad, batch_size, q_length, local_size, device):
        return eager_mask(**args)
    return pad


_CHECK_ROWS = 256  # rows of the mask compared at once: 256 x T booleans


def _agrees(fn: Any, pad: Optional[torch.Tensor], batch: int, t: int,
            window: Optional[int], device: torch.device) -> bool:
    """Whether ``fn`` (transformers' mask function) is the index pattern (causal, ``window``,
    the padding) at every row of every batch row, compared ``_CHECK_ROWS`` rows at a time on
    ``device`` (the mask's own). Any error evaluating ``fn`` here is a mismatch: eager's mask."""
    kv = torch.arange(t, device=device)[None, :]
    try:
        for b in range(batch):
            row_pad = None if pad is None else pad[b:b + 1].to(device)
            for r0 in range(0, t, _CHECK_ROWS):
                r1 = min(r0 + _CHECK_ROWS, t)
                q = torch.arange(r0, r1, device=device)[:, None]
                want = _allowed(r0, r1, 0, t, window, row_pad, device)[0, 0]
                got = torch.as_tensor(fn(torch.tensor(b, device=device),
                                         torch.tensor(0, device=device), q, kv),
                                      device=device).to(torch.bool).expand(r1 - r0, t)
                # transformers may add the padding inside its own mask builder rather than in
                # the function it hands over: the padding is applied to both sides here
                if row_pad is not None:
                    got = got & row_pad.reshape(1, -1)
                if not torch.equal(got, want):
                    return False
    except Exception:  # noqa: BLE001 -- a pattern this cannot evaluate is not one it computes
        return False
    return True


def _attention_modules(model: torch.nn.Module) -> list:
    """The modules that call transformers' attention function: each family's ``...Attention``."""
    return [m for m in model.modules() if type(m).__name__.endswith("Attention")]


def route_attention(model: torch.nn.Module, queries: int, trainer: Any = None,
                    record: Optional[dict] = None) -> None:
    """Point ``model``'s attention at ``attention_forward`` and its masks at ``mask_function``,
    as poros.core.fused.attention routes SDPA, with this model's own state (``_Routed``:
    ``queries`` a chunk, its fallbacks to ``trainer``'s record) on its attention modules."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    state = _Routed(queries, trainer, record)
    for module in _attention_modules(model):
        setattr(module, STATE, state)
    AttentionInterface.register(NAME, attention_forward)
    AttentionMaskInterface.register(NAME, mask_function)
    configs = [model.config]
    text = getattr(model.config, "get_text_config", None)
    if text is not None and text() is not model.config:
        configs.append(text())
    setter = getattr(model, "set_attn_implementation", None)
    if setter is not None:
        try:
            setter(NAME)
        except (ValueError, KeyError, AttributeError):
            pass
    for c in configs:
        c._attn_implementation = NAME


# -- the loss -----------------------------------------------------------------------------------


def _capped(z: torch.Tensor, cap: Optional[float]) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(logits as the plain loss takes them, the tanh where capped): ``tanh(z / cap) * cap``."""
    if cap is None:
        return z, None
    t = torch.tanh(z / cap)
    return t * cap, t


def _tiles(n: int, rows: int) -> list[tuple[int, int]]:
    return [(r, min(r + rows, n)) for r in range(0, n, rows)]


class _ChunkedLogprob(torch.autograd.Function):
    """log p(target) of each row of ``head(h)`` (soft-capped where ``cap``): h [N, hidden],
    target [N] (any index in the vocabulary) -> [N]. Keeps h, the targets and each row's
    log-sum-exp; the backward computes each tile's softmax again."""

    @staticmethod
    def forward(ctx, h, target, head, cap, rows):
        n_rows = h.shape[0]
        m = h.new_full((n_rows,), float("-inf"))
        se = h.new_zeros(n_rows)
        tgt = h.new_zeros(n_rows)
        tiles = _tiles(n_rows, rows)
        for a, b in head.spans:
            w = head.chunk(a, b, h.device)
            for r0, r1 in tiles:
                s, _ = _capped(F.linear(h[r0:r1], w), cap)
                y = target[r0:r1]
                hit = (y >= a) & (y < b)
                got = s.gather(1, (y - a).clamp(0, b - a - 1)[:, None])[:, 0]
                tgt[r0:r1] = torch.where(hit, got, tgt[r0:r1])
                top = torch.maximum(m[r0:r1], s.amax(1))
                se[r0:r1] = (se[r0:r1] * torch.exp(m[r0:r1] - top)
                             + torch.exp(s - top[:, None]).sum(1))
                m[r0:r1] = top
            del w
        lse = m + torch.log(se)
        ctx.save_for_backward(h, target, lse)
        ctx.head, ctx.cap, ctx.tiles = head, cap, tiles
        return tgt - lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        h, target, lse = ctx.saved_tensors
        head, cap = ctx.head, ctx.cap
        dh = torch.zeros_like(h)
        for a, b in head.spans:
            w = head.chunk(a, b, h.device)
            for r0, r1 in ctx.tiles:
                s, t = _capped(F.linear(h[r0:r1], w), cap)
                d = -torch.exp(s - lse[r0:r1, None])  # d log p(y) / d s = onehot(y) - softmax
                # the target's one-hot by comparison: a scatter has no deterministic kernel on
                # mps, and a Mac run trains with deterministic algorithms on
                cols = torch.arange(a, b, device=d.device)
                d = d + (cols[None, :] == target[r0:r1, None]).to(d.dtype)
                d = d * grad[r0:r1, None]
                if t is not None:
                    d = d * (1 - t * t)
                dh[r0:r1] += torch.mm(d, w)
            del w
        return dh, None, None, None, None


class _OneReadLogprob(torch.autograd.Function):
    """``_ChunkedLogprob`` for a head read from the drive (``ChunkedHead.one_read``): each span of
    its rows is read once an update, not again for the backward. The gradient of a row's
    log p(target) needs the softmax, and so the whole row's log-sum-exp, only as one factor: the
    forward sums it unscaled beside the running log-sum-exp, scaled along with it, and divides at
    the end. Keeps that gradient, [N, hidden]."""

    @staticmethod
    def forward(ctx, h, target, head, cap, rows):
        n_rows, graded = h.shape[0], ctx.needs_input_grad[0]
        m, se, tgt = h.new_full((n_rows,), float("-inf")), h.new_zeros(n_rows), h.new_zeros(n_rows)
        soft, own = (torch.zeros_like(h), torch.zeros_like(h)) if graded else (None, None)
        tiles = _tiles(n_rows, rows)
        for a, b, w in head.read(h.device):
            for r0, r1 in tiles:
                s, t = _capped(F.linear(h[r0:r1], w), cap)
                y = target[r0:r1]
                hit, at = (y >= a) & (y < b), (y - a).clamp(0, b - a - 1)
                tgt[r0:r1] = torch.where(hit, s.gather(1, at[:, None])[:, 0], tgt[r0:r1])
                top = torch.maximum(m[r0:r1], s.amax(1))
                p, was = torch.exp(s - top[:, None]), torch.exp(m[r0:r1] - top)
                se[r0:r1] = se[r0:r1] * was + p.sum(1)
                m[r0:r1] = top
                if graded:
                    slope = torch.ones_like(s) if t is None else 1 - t * t
                    soft[r0:r1] = soft[r0:r1] * was[:, None] + torch.mm(p * slope, w)
                    mine = w.index_select(0, at) * slope.gather(1, at[:, None])
                    own[r0:r1] = torch.where(hit[:, None], mine, own[r0:r1])
        if graded:
            ctx.save_for_backward(own - soft / se[:, None])
        return tgt - (m + torch.log(se))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return ctx.saved_tensors[0] * grad[:, None], None, None, None, None


def logprobs(hidden: torch.Tensor, target: torch.Tensor, head: Any, cap: Optional[float],
             rows: int) -> torch.Tensor:
    """log p(target) at every position of the final norm's output ``hidden`` [B, T, hidden], as
    poros.train.run.token_logprobs takes it of the whole logits (soft-capped as
    ``_logits_from_hidden`` caps them), never holding the logits whole. A target of ``IGNORE``
    (-100, cross-entropy's ignore index) gives 0 and no gradient, as token_logprobs gives it;
    any other target outside the vocabulary is refused, as cross-entropy refuses it."""
    target = target.to(hidden.device)
    ignored = target == IGNORE
    if bool(((target < 0) & ~ignored).any() | (target >= head.out_features).any()):
        raise ValueError(f"a target outside the vocabulary of {head.out_features} tokens "
                         f"(neither a token nor {IGNORE}, the ignore index)")
    # one read of the head for every row of the batch
    if getattr(head, "one_read", False):
        lp = _OneReadLogprob.apply(hidden.flatten(0, 1), target.flatten().clamp_min(0), head, cap,
                                   rows).view_as(target)
    else:
        lp = torch.stack([_ChunkedLogprob.apply(hidden[i], target[i].clamp_min(0), head, cap, rows)
                          for i in range(hidden.shape[0])])
    return torch.where(ignored, torch.zeros((), dtype=lp.dtype, device=lp.device), lp)


def chunked_loss(hidden: torch.Tensor, labels: torch.Tensor, head: Any, cap: Optional[float],
                 rows: int) -> torch.Tensor:
    """The shifted mean cross-entropy ``PorosTrainer._compute_loss`` takes of the head's logits
    (soft-capped as ``_logits_from_hidden`` caps them), from the final norm's output ``hidden``
    [B, T, hidden], never holding the logits whole."""
    labels = labels.to(hidden.device)
    valid = labels[:, 1:] != IGNORE
    lp = logprobs(hidden[:, :-1, :], labels[:, 1:], head, cap, rows)
    return -(lp * valid).sum() / valid.sum()


# -- the run ------------------------------------------------------------------------------------


def _mac_head():
    from poros.train.head import DeviceHead

    class MacHead(DeviceHead):
        """The trainer's head on a Mac whose run chunks its loss (``Decision.loss``): a dense
        model's training loss through ``chunked_loss``; anything else as DeviceHead has it."""

        def __init__(self, trainer: Any, decision: Decision) -> None:
            super().__init__(trainer)
            self.decision = decision

        def loss(self, hidden: torch.Tensor, labels: torch.Tensor, *, normed: bool) -> torch.Tensor:
            from poros.metal.head import ChunkedHead

            t = self._trainer
            head = t._get_lm_head()
            if (labels is None or getattr(t.model, "_poros_moe_store", None) is not None
                    or not isinstance(head, ChunkedHead) or hidden.dtype != torch.float32):
                return super().loss(hidden, labels, normed=normed)
            if not normed:
                final_norm = t._get_final_norm()
                if final_norm is not None:
                    hidden = final_norm(hidden)
            return chunked_loss(self.scaled(hidden), labels, head, t._final_logit_softcapping(),
                                self.decision.rows)

        def run_logprobs(self, feed: dict, batch: Any) -> Optional[torch.Tensor]:
            """poros.Run's ``[B, T]`` log p(target), masked, through ``logprobs``; None before
            any forward where the whole path stands (a MoE model, another head). Once its
            forward has run it answers from it: a hidden state the chunked head does not take
            (not fp32) goes through the whole logits, never to a second forward."""
            if not self._takes_chunks():
                return None
            hidden, _ = self._trainer._forward_train_logits(
                {"input_ids": feed["input_ids"], "attention_mask": feed["attention_mask"]},
                hidden_only=True)
            return self._logprobs_of(hidden, batch)

        def run_eval_logprobs(self, feed: dict, batch: Any) -> Optional[torch.Tensor]:
            """``run_logprobs`` for poros.Run's pass without gradients (eval, scoring,
            Run.reference): the eval forward, then the same head."""
            if not self._takes_chunks():
                return None
            hidden, _ = self._trainer._forward_eval_logits(
                {"input_ids": feed["input_ids"], "attention_mask": feed["attention_mask"]},
                hidden_only=True)
            return self._logprobs_of(hidden, batch)

        def _takes_chunks(self) -> bool:
            from poros.metal.head import ChunkedHead

            t = self._trainer
            return (getattr(t.model, "_poros_moe_store", None) is None
                    and isinstance(t._get_lm_head(), ChunkedHead))

        def _logprobs_of(self, hidden: torch.Tensor, batch: Any) -> torch.Tensor:
            """The masked ``[B, T]`` log p(target) of the last block's output ``hidden``."""
            from poros.train.run import token_logprobs

            t = self._trainer
            if hidden.dtype != torch.float32:  # the whole logits, from this same forward
                return token_logprobs(t._logits_from_hidden(hidden), batch)
            final_norm = t._get_final_norm()
            if final_norm is not None:
                hidden = final_norm(hidden)
            want = batch.tensors(hidden.device)
            return logprobs(self.scaled(hidden), want["target"], t._get_lm_head(),
                            t._final_logit_softcapping(), self.decision.rows) * want["mask"]

    return MacHead


def run_eval_logprobs(engine: Any, feed: dict, batch: Any) -> Optional[torch.Tensor]:
    """``run_logprobs`` for poros.Run's pass without gradients: the masked log p(target) a chunk
    of logits at a time where the run's rule chunks the loss; None (the whole logits) otherwise."""
    take = getattr(getattr(engine, "head", None), "run_eval_logprobs", None)
    return take(feed, batch) if take is not None else None


def run_logprobs(engine: Any, feed: dict, batch: Any) -> Optional[torch.Tensor]:
    """What poros.Run.forward_backward asks of a Mac run whose rule chunks the loss: the masked
    log p(target) a chunk of logits at a time; None (the whole logits, as before) otherwise."""
    head = getattr(engine, "head", None)
    take = getattr(head, "run_logprobs", None)
    return take(feed, batch) if take is not None else None


def install(trainer: Any, model: torch.nn.Module) -> Decision:
    """Decide once for the run (``poros.metal.longrow.decide``) and route what it says; record
    the decision as ran_compute's ``mac_long_rows``. Off, nothing of the model or the trainer
    changes."""
    from poros.metal import longrow
    from poros.metal.pack import parts_of

    cfg = trainer.config
    shapes = longrow.Shapes.of(model.config, dense=not parts_of(model).moe)
    decision = longrow.effective(cfg, seq=cfg.max_seq_length, batch=longrow.rows_per_pass(cfg),
                                 shapes=shapes, cap=longrow.cap_bytes())
    apply_decision(trainer, model, decision)
    return decision


def apply_decision(trainer: Any, model: torch.nn.Module, decision: Decision) -> None:
    """Route attention and the loss as ``decision`` says, undoing what an earlier decision of
    this trainer routed, and record it as ran_compute's ``mac_long_rows``."""
    from poros.train.head import DeviceHead

    if decision.attention:
        route_attention(model, decision.queries, trainer, decision.record())
    else:
        _unroute_attention(model)
    if decision.loss:
        trainer.head = _mac_head()(trainer, decision)
    elif type(trainer.head) is not DeviceHead and hasattr(trainer.head, "decision"):
        trainer.head = DeviceHead(trainer)
    trainer.compute.note(mac_long_rows=decision.record())


def _unroute_attention(model: torch.nn.Module) -> None:
    """Point a model ``route_attention`` routed back at eager attention, as a Mac loads it, and
    take its routed state off its attention modules."""
    for module in _attention_modules(model):
        if hasattr(module, STATE):
            delattr(module, STATE)
    configs = [model.config]
    text = getattr(model.config, "get_text_config", None)
    if text is not None and text() is not model.config:
        configs.append(text())
    if not any(getattr(c, "_attn_implementation", None) == NAME for c in configs):
        return
    setter = getattr(model, "set_attn_implementation", None)
    if setter is not None:
        try:
            setter("eager")
        except (ValueError, KeyError, AttributeError):
            pass
    for c in configs:
        c._attn_implementation = "eager"


WHY_RESUMED = "kept from the checkpoint's run: {was}"
WHY_LEGACY = ("checkpoint saved before mac_long_rows; kept eager attention and whole loss to match "
              "its run")


def keep_checkpoint_long_rows(trainer: Any, saved: Optional[dict]) -> None:
    """A resume, or an eval of a run's checkpoint, computes attention and the loss as the run
    recorded (its poros_config.json's ran_compute ``mac_long_rows``), so another Mac or another
    release at a restart cannot change a run's bits midway. A checkpoint that records none
    (written before these paths, by 1.0.0) ran eager attention and the whole loss: so does its
    resume. No readable config at all (``saved`` None): this trainer's own decision stands."""
    if not getattr(trainer, "_metal", False) or not isinstance(saved, dict):
        return
    from poros.metal import longrow

    was = (saved.get("ran_compute") or {}).get("mac_long_rows")
    target = longrow.recorded_decision(was)
    legacy = not (isinstance(was, dict) and was.get("attention"))
    said = ({"attention": WHY_LEGACY, "loss": WHY_LEGACY} if legacy
            else {k: WHY_RESUMED.format(was=v) for k, v in target.why.items()})
    # not said before the load, and only where a setting could yield: the shapes cost a walk
    if (getattr(trainer.config, "_mac_long_rows_resumed", None) is None
            and getattr(trainer.config, "mac_long_rows", None) is not None):
        from poros.metal.pack import parts_of

        model = trainer.model
        shapes = longrow.Shapes.of(model.config, dense=not parts_of(model).moe)
        longrow.warn_if_setting_yields(trainer.config, target, shapes)
    now = (trainer.config.ran_compute or {}).get("mac_long_rows") or {}
    same = (now.get("attention") == ("chunked" if target.attention else "eager")
            and now.get("loss") == ("chunked" if target.loss else "whole")
            and int(now.get("queries_per_chunk") or 0) == target.queries
            and int(now.get("rows_per_chunk") or 0) == target.rows)
    if same:
        return
    apply_decision(trainer, trainer.model,
                   Decision(attention=target.attention, loss=target.loss, queries=target.queries,
                            rows=target.rows, why=said, true_chunks=target.true_chunks))
