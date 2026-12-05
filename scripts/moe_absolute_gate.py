"""Absolute GPU gate for poros.moe: bitwise parity, speed, and eval CE.

Checks streamed-vs-resident bitwise parity, step speed and eval CE; default model
Qwen/Qwen3-30B-A3B-Instruct-2507.

Usage on a CUDA machine:
    python scripts/moe_absolute_gate.py --out moe_absolute.json
    python scripts/moe_absolute_gate.py --model Qwen/Qwen3-30B-A3B-Instruct-2507
    python scripts/moe_absolute_gate.py --loader streamed  # poros.moe.load
    python scripts/moe_absolute_gate.py --loader streamed --store ssd --store-path DIR
        # both arms read the experts from DIR's .sss (built on first use): streamed from the
        # SSD (poros.sss.SsdSource) vs every expert resident in VRAM
    python scripts/moe_absolute_gate.py --lora-dropout 0.05  # PorosConfig default
    python scripts/moe_absolute_gate.py --expert-compute default
        # both arms ask prepare_moe for the expert compute a CUDA run of the family's defaults
        # asks for (poros.core.compute.choose: "auto" where the fused kernels can run here, which
        # prepare_moe settles layer by layer: Inkling 2's fused experts on this card's check);
        # the default, "reference", is the bucketed reference compute every receipt ran so far
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any, Optional

log = logging.getLogger("moe_absolute_gate")

DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"

TRAIN_TEXTS = [
    "Poros streams frozen NF4 expert slices during QLoRA so a Mixture-of-Experts "
    "checkpoint can train on a single GPU without dropping routed experts.",
    "Bitwise parity means the streamed run and the fully resident run produce "
    "identical losses, gradients, and adapter weights at every optimizer step.",
    "The router stays frozen. Only expert LoRA adapters receive gradients. "
    "Dense parameters either stream through the existing blockwise engine or "
    "stay pinned when the leftover model already fits.",
    "Qwen3-MoE fused experts are gate_up_proj and down_proj per layer. Stock "
    "bitsandbytes cannot quantize that 3-D layout, which is why poros.moe "
    "owns the NF4 store and the expert residency manager.",
]
EVAL_TEXTS = [
    "Held-out evaluation uses different sentences so eval CE is not a replay of "
    "the training tokens. Streamed and resident must still match exactly.",
    "A second eval span covers tool use, code, and multilingual leftovers so "
    "the CE is not a single padded line. The number is quality under the "
    "parity claim, not a public leaderboard score.",
    "If streamed and resident disagree here, the training losses already failed "
    "or the eval path diverged after the last optimizer step.",
]


def _log(msg: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)
    log.info(msg)


def _check_model_type(model_id: str, model_type: str | None) -> None:
    from poros.moe.arch import MOE_FAMILIES

    if model_type not in MOE_FAMILIES:
        raise SystemExit(
            f"{model_id} has model_type={model_type!r}; prepare_moe accepts "
            f"{sorted(MOE_FAMILIES)}. Qwen3.8-27B is dense. Use {DEFAULT_MODEL}."
        )


def _tokenize(tokenizer, texts: list[str], seq_len: int, device: str):
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        add_special_tokens=True,
    )
    return encoded["input_ids"].to(device)


def _ssd_options(store_path: str) -> dict[str, Any]:
    """The SSD source's options as ``PorosTrainer`` sets them (poros.train.trainer._setup_moe)."""
    from poros.sss.probe import probe

    found = probe(store_path)
    return {"bandwidth": found.bandwidth, "latency_bandwidth": found.b_ssd_qd1,
            "threads": max(8, found.queue_depth)}


def _load_model(model_id: str, loader: str, store: str = "ram", store_path: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    from poros.core.arch_registry import registry_type

    _log(f"loading {model_id} on CPU bf16 ({loader} loader, store {store})")
    started = time.perf_counter()
    if loader == "streamed":
        from poros.moe.load import load_moe_streamed

        ssd = {"store": "ssd", "store_path": store_path, "ssd_options": _ssd_options(store_path)
               } if store == "ssd" else {}
        model = load_moe_streamed(model_id, torch.bfloat16, **ssd)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
    _check_model_type(model_id, registry_type(model.config))
    _log(f"loaded in {time.perf_counter() - started:.1f}s")
    return model


EXPERT_COMPUTE = ("reference", "fused", "auto", "default")


def resolve_expert_compute(asked: str, *, cuda: bool, triton: bool | None = None,
                           gpu_reason: str | None = None, store: str = "ram") -> str:
    """The ``MoeConfig.expert_compute`` both arms ask for. "default": what a run of the
    family's default settings asks for on this machine (``poros.core.compute.choose`` on a
    ``PorosConfig`` of defaults with this ``store``, as ``PorosTrainer`` asks it: "auto" where
    the fused kernels can run, which ``prepare_moe`` settles layer by layer); any other value
    as given."""
    if asked not in EXPERT_COMPUTE:
        raise SystemExit(f"--expert-compute {asked!r}: one of {', '.join(EXPERT_COMPUTE)}")
    if asked != "default":
        return asked
    from poros.core.compute import choose
    from poros.core.config import PorosConfig

    defaults = PorosConfig(model_name_or_path="gate", store=store,
                           store_path="." if store == "ssd" else None)
    return choose(defaults, entry="moe", cuda=cuda, triton=triton,
                  gpu_reason=gpu_reason).moe_expert


def adapter_snapshot(model: Any) -> dict[str, Any]:
    """The trainable parameters, copied to the CPU: no second copy on the card, so the peak the
    gate reports is the arm's own."""
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()
            if p.requires_grad}


def adapters_moved(before: dict[str, Any], after: dict[str, Any], *, losses=(),
                   grad_norms=()) -> dict[str, Any]:
    """How many adapter tensors the arm's steps changed, of how many, the largest change, and
    whether everything the arm produced is finite: a run that trained moved some (a LoRA B starts
    at zero), by a finite, nonzero amount, with finite losses, gradient norms and weights
    (``trained``). Both sides are read on the CPU in float32, whatever device they come from: a
    NaN weight never equals itself, so ``moved`` alone would count it."""
    import math

    import torch

    def cpu(t: Any) -> Any:
        return t.detach().to("cpu", torch.float32)

    moved, largest, finite = 0, 0.0, True
    for n, t in after.items():
        a, b = cpu(t), cpu(before[n])
        finite = finite and bool(torch.isfinite(a).all())
        if not torch.equal(a, b):
            moved += 1
            largest = max(largest, float((a - b).abs().max()))
    finite = finite and all(math.isfinite(float(x)) for x in [*losses, *grad_norms])
    trained = bool(finite and moved > 0 and math.isfinite(largest) and largest > 0)
    return {"tensors": len(after), "moved": moved, "max_abs_change": largest, "finite": finite,
            "trained": trained}


class AttentionRecord:
    """One arm's Inkling 2 attention, as it ran: every call counted by its path (fused: the
    tiled attention, ``ctx.attention`` set; eager: the attention with the T x T tensors), and the
    model's one verdict (``poros_attention_run``: path kernel or torch, and why). A family without
    that attention records nothing (``record`` returns None). Counting wraps the class's forward
    for the arm only; it computes nothing."""

    def __init__(self) -> None:
        self.calls = {"fused": 0, "eager": 0}
        self._real = None

    def __enter__(self) -> "AttentionRecord":
        try:
            from poros.moe.inkling2 import modeling
        except ImportError:  # no torch or transformers: nothing to count
            return self
        self._cls, self._real = modeling.Attention, modeling.Attention.forward
        calls, real = self.calls, self._real

        def forward(attn, hidden, key_hidden, value_hidden, ctx, *a, **k):
            calls["fused" if getattr(ctx, "attention", None) is not None else "eager"] += 1
            return real(attn, hidden, key_hidden, value_hidden, ctx, *a, **k)

        self._cls.forward = forward
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._real is not None:
            self._cls.forward = self._real

    def record(self, model: Any) -> Optional[dict[str, Any]]:
        """``{"asked", "calls", "verdict", "path"}`` for a model with Inkling 2's attention."""
        runs = [m.poros_attention_run for m in model.modules()
                if isinstance(getattr(m, "poros_attention_run", None), dict)]
        if not runs and not any(self.calls.values()):
            return None
        from poros.moe.inkling2.modeling import attention_setting

        verdict = next((r.get("verdict") for r in runs if r.get("verdict")), None)
        verdict = {k: (list(v) if isinstance(v, tuple) else v) for k, v in verdict.items()} \
            if isinstance(verdict, dict) else None
        ran = ("fused" if self.calls["fused"] and not self.calls["eager"] else
               "eager" if self.calls["eager"] and not self.calls["fused"] else
               "mixed" if any(self.calls.values()) else "none")
        return {"asked": attention_setting(), "ran": ran, "calls": dict(self.calls),
                "verdict": verdict,
                "path": (verdict or {}).get("path") if ran == "fused" else ran}


def _gpu_identity() -> dict[str, Any]:
    import subprocess

    import torch
    import transformers

    props = torch.cuda.get_device_properties(0)
    smi = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,"
            "pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return {
        "name": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_bytes": int(props.total_memory),
        "nvidia_smi": smi,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


def _peak_vram() -> int:
    import torch

    return int(torch.cuda.max_memory_allocated())


def _reset_peak() -> None:
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _padded_rows(tokenizer, count: int, seq_len: int, device: str) -> dict[str, Any]:
    """A real padded batch: oasst1 rows of different lengths, with a mask, pads out of the loss."""
    from datasets import load_dataset

    texts: list[str] = []
    for row in load_dataset("OpenAssistant/oasst1", split="train"):
        text = row.get("text") or ""
        if (
            row.get("lang") == "en"
            and 100 < len(text)
            and not any(len(text) == len(t) for t in texts)
        ):
            texts.append(text)
            if len(texts) == count:
                break
    if len(texts) < count:
        raise SystemExit(f"only {len(texts)} usable oasst1 rows")
    encoded = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=seq_len
    )
    mask = encoded["attention_mask"]
    if bool(mask.all()):
        raise SystemExit("the batch has no padding, so it would not test the padded path")
    labels = encoded["input_ids"].clone()
    labels[mask == 0] = -100
    return {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": mask.to(device),
        "labels": labels.to(device),
    }


def _train(model, input_ids, *, steps: int, lr: float, attention_mask=None, labels=None):
    import torch

    from poros.moe.gates import _train_adapter_steps

    torch.cuda.synchronize()
    started = time.perf_counter()
    trace = _train_adapter_steps(
        model, input_ids, steps=steps, lr=lr, attention_mask=attention_mask, labels=labels
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return trace, elapsed / steps


def _eval_ce_tensor(model, input_ids):
    import torch

    model.eval()
    with torch.no_grad():
        loss = model(input_ids=input_ids, labels=input_ids).loss.detach().clone()
    model.train()
    return loss


def run_gate(
    *,
    model_id: str,
    steps: int,
    seq_len: int,
    lr: float,
    seed: int,
    device: str,
    loader: str = "hf",
    lora_dropout: float = 0.0,
    padded_rows: int = 0,
    store: str = "ram",
    store_path: str | None = None,
    expert_compute: str = "reference",
) -> dict[str, Any]:
    import gc
    import resource

    import torch
    from transformers import AutoConfig

    from poros.core.arch_registry import registry_type
    from poros.core.determinism import enforce_determinism
    from poros.moe.arch import MoeArch
    from poros.moe.prepare import MoeConfig, default_backends, prepare_moe, streaming_config

    if device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("moe_absolute_gate requires CUDA")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    enforce_determinism()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    _log(f"config {model_id}")
    from poros.moe import carried

    for _kind in carried.CARRIED:
        carried.ensure_registered(_kind)  # Carried decoders (Inkling 2 Mini, Qwen4 MoE)
    config = AutoConfig.from_pretrained(model_id)
    model_type = registry_type(config)
    _check_model_type(model_id, model_type)
    from poros.core.tokenizer import load_tokenizer

    tokenizer = load_tokenizer(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    capacity = streaming_config(config).capacity_bytes
    text = getattr(config, "text_config", None) or config
    train_ids = _tokenize(tokenizer, TRAIN_TEXTS, seq_len, device)
    padded = _padded_rows(tokenizer, padded_rows, seq_len, device) if padded_rows else None
    eval_ids = _tokenize(tokenizer, EVAL_TEXTS, seq_len, device)
    backends = default_backends()
    arms: dict[str, dict[str, Any]] = {}
    gpu = _gpu_identity()
    from poros.core.card import capability, triton_reason

    compute = resolve_expert_compute(
        expert_compute, cuda=True, gpu_reason=triton_reason(capability(torch.device(device))),
        store=store)
    _log(f"expert compute asked: {expert_compute} -> {compute}")
    _log(
        f"gpu={gpu['name']} sm={gpu['compute_capability']} "
        f"vram={gpu['total_memory_bytes']} one_layer={capacity}"
    )

    for label, streamed in (("streamed", True), ("resident", False)):
        gc.collect()
        _reset_peak()
        torch.manual_seed(seed)  # both arms draw the same dropout masks
        model = _load_model(model_id, loader, store, store_path)
        if hasattr(getattr(model, "_poros_moe_store", None), "max_layer_nbytes"):
            # a store whose layers differ in size (Inkling 2's released experts): its own budget
            capacity = streaming_config(model.config, store=model._poros_moe_store).capacity_bytes
        if not arms:  # the process high-water mark is this load's own peak only here
            load_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        moe_cfg = MoeConfig(
            streamed=streamed,
            capacity_bytes=capacity if streamed else 0,
            look_ahead=1 if streamed else 0,
            lora_rank=16,
            lora_alpha=32,
            lora_dropout=lora_dropout,
            seed=seed,
            device=device,
            expert_compute=compute,
        )
        _log(f"prepare_moe {label} streamed={streamed}")
        prepared = time.perf_counter()
        report = prepare_moe(model, moe_cfg, backends=backends)
        _log(
            f"prepare_moe {label} done in {time.perf_counter() - prepared:.1f}s "
            f"dense_streamed={report.dense_streamed} "
            f"experts={report.experts_quantized} blocks={report.blocks_installed} "
            f"expert_compute={report.expert_compute} reason={report.expert_compute_reason}"
        )
        if compute in ("reference", "fused") and report.expert_compute != compute:
            raise SystemExit(f"the {label} arm asked for the {compute} expert compute and runs "
                             f"{report.expert_compute} ({report.expert_compute_reason})")
        before = adapter_snapshot(model)
        _log(f"train {label} steps={steps} seq_len={seq_len}")
        model.train()  # as PorosTrainer does; from_pretrained leaves the base in eval mode
        with AttentionRecord() as attention_seen:
            if padded is None:
                trace, sec_per_step = _train(model, train_ids, steps=steps, lr=lr)
            else:
                trace, sec_per_step = _train(
                    model,
                    padded["input_ids"],
                    steps=steps,
                    lr=lr,
                    attention_mask=padded["attention_mask"],
                    labels=padded["labels"],
                )
        attention = attention_seen.record(model)
        _log(f"{label} attention: {json.dumps(attention, default=str)}")
        moved = adapters_moved(before, trace.final_adapters, losses=trace.losses,
                               grad_norms=trace.grad_norms)
        del before
        # the trained adapters to the CPU, and their copy on the card (poros.moe.gates clones them
        # where they live: the on-card check's code, left as it is) released before the eval and
        # the next arm
        final_adapters = {k: v.detach().cpu() for k, v in trace.final_adapters.items()}
        trace.final_adapters.clear()
        eval_loss = _eval_ce_tensor(model, eval_ids).detach().cpu()
        peak = _peak_vram()
        _log(
            f"{label} sec/step={sec_per_step:.4f} peak_vram={peak} "
            f"eval_ce={float(eval_loss):.6f} last_loss={float(trace.losses[-1]):.6f}"
        )
        arms[label] = {
            "adapters": moved,
            "attention": attention,
            "report": {
                "expert_compute": report.expert_compute,
                "expert_compute_reason": report.expert_compute_reason,
                "guarantee": report.guarantee,
                "streamed": report.streamed,
                "dense_streamed": report.dense_streamed,
                "experts_quantized": report.experts_quantized,
                "blocks_installed": report.blocks_installed,
                "warnings": list(report.warnings),
            },
            "losses": [float(x) for x in trace.losses],
            "loss_tensors": [t.detach().cpu() for t in trace.losses],
            "grad_tensors": [t.detach().cpu() for t in trace.grad_norms],
            "adapter_tensors": final_adapters,
            "eval_loss_tensor": eval_loss,
            "eval_loss": float(eval_loss),
            "sec_per_step": sec_per_step,
            "peak_vram_bytes": peak,
            "capacity_bytes": capacity if streamed else 0,
        }
        del model, trace, final_adapters  # nothing of this arm's on the card in the next one
        gc.collect()
        torch.cuda.empty_cache()

    s, r = arms["streamed"], arms["resident"]
    loss_equal = all(torch.equal(a, b) for a, b in zip(s["loss_tensors"], r["loss_tensors"]))
    grad_equal = all(torch.equal(a, b) for a, b in zip(s["grad_tensors"], r["grad_tensors"]))
    adapter_names = sorted(s["adapter_tensors"])
    adapter_equal = adapter_names == sorted(r["adapter_tensors"]) and all(
        torch.equal(s["adapter_tensors"][n], r["adapter_tensors"][n]) for n in adapter_names
    )
    eval_equal = torch.equal(s["eval_loss_tensor"], r["eval_loss_tensor"])
    max_abs = max(float((a - b).abs().max()) for a, b in zip(s["loss_tensors"], r["loss_tensors"]))
    parity_ok = bool(loss_equal and grad_equal and adapter_equal and max_abs == 0.0)
    quality_ok = bool(eval_equal)
    # both arms trained: finite, and their adapters moved (adapters_moved)
    trained_ok = bool(s["adapters"]["trained"] and r["adapters"]["trained"])

    def _arm_public(arm: dict[str, Any]) -> dict[str, Any]:
        skip = {"loss_tensors", "grad_tensors", "adapter_tensors", "eval_loss_tensor"}
        return {k: v for k, v in arm.items() if k not in skip}

    receipt = {
        "schema": "poros.moe.absolute_gate.v1",
        "model_id": model_id,
        "model_type": str(model_type),
        "loader": loader,
        "store": store,
        "load_host_rss_high_water_bytes": load_rss,
        "arch": {
            "hidden_size": int(text.hidden_size),
            # One expert's width (intermediate_size on olmoe/mixtral); key kept for the schema.
            "moe_intermediate_size": MoeArch.from_config(config).intermediate_size,
            "num_hidden_layers": int(text.num_hidden_layers),
            "num_experts": int(text.num_experts),
            "num_experts_per_tok": MoeArch.from_config(config).layout.top_k,
        },
        "rejected_today": {
            "Qwen/Qwen3.8-27B": "dense Gated DeltaNet + FFN, not qwen3_moe",
            "Qwen/Qwen3.8-2.4T-A95B": "MoE but 2.4T, not a 48GB card",
        },
        "steps": steps,
        "seq_len": seq_len,
        "expert_compute_asked": expert_compute,
        "expert_compute_requested": compute,
        "lr": lr,
        "lora_dropout": lora_dropout,
        "seed": seed,
        "gpu": gpu,
        "one_layer_capacity_bytes": capacity,
        "parity": {
            "losses_bitwise_equal": bool(loss_equal),
            "grad_norms_bitwise_equal": bool(grad_equal),
            "adapter_weights_bitwise_equal": bool(adapter_equal),
            "max_abs_loss_diff": max_abs,
            "passed": parity_ok,
        },
        "speed": {
            "streamed_sec_per_step": s["sec_per_step"],
            "resident_sec_per_step": r["sec_per_step"],
            "streamed_over_resident": (
                s["sec_per_step"] / r["sec_per_step"] if r["sec_per_step"] else None
            ),
            "streamed_peak_vram_bytes": s["peak_vram_bytes"],
            "resident_peak_vram_bytes": r["peak_vram_bytes"],
        },
        "quality": {
            "eval_ce_streamed": s["eval_loss"],
            "eval_ce_resident": r["eval_loss"],
            "eval_ce_bitwise_equal": bool(eval_equal),
            "passed": quality_ok,
        },
        "trained": {"streamed": s["adapters"], "resident": r["adapters"], "passed": trained_ok},
        "streamed": _arm_public(s),
        "resident": _arm_public(r),
        "passed": bool(parity_ok and quality_ok and trained_ok),
    }
    headline = {
        "parity": receipt["parity"]["passed"],
        "quality": receipt["quality"]["passed"],
        "trained": trained_ok,
        # what each arm ran: its expert compute, and its attention's path and calls (Inkling 2)
        "ran": {arm: {"experts": a["report"]["expert_compute"],
                      "attention": None if a["attention"] is None else {
                          "path": a["attention"]["path"], **a["attention"]["calls"]}}
                for arm, a in (("streamed", s), ("resident", r))},
        "max_abs_loss_diff": max_abs,
        "streamed_sec_per_step": s["sec_per_step"],
        "resident_sec_per_step": r["sec_per_step"],
    }
    verdict = "PASS" if receipt["passed"] else "FAIL"
    _log(f"ABSOLUTE GATE {verdict} {json.dumps(headline)}")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--loader", choices=("hf", "streamed"), default="hf")
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--store", choices=("ram", "ssd"), default="ram",
                        help="ssd: both arms read the experts from --store-path's .sss "
                        "(--loader streamed)")
    parser.add_argument("--store-path", default=None)
    parser.add_argument(
        "--padded-rows",
        type=int,
        default=0,
        help="train on this many real oasst1 rows, padded, with an attention mask",
    )
    parser.add_argument("--expert-compute", default="reference", choices=EXPERT_COMPUTE,
                        help="what both arms ask prepare_moe for (default: reference, as every "
                        "receipt so far); default: a run of the family's default settings' ask")
    parser.add_argument("--out", default="moe_absolute.json")
    args = parser.parse_args()
    if args.store == "ssd" and (args.loader != "streamed" or not args.store_path):
        parser.error("--store ssd needs --loader streamed and --store-path")
    receipt = run_gate(
        model_id=args.model,
        steps=args.steps,
        seq_len=args.seq_len,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        loader=args.loader,
        lora_dropout=args.lora_dropout,
        padded_rows=args.padded_rows,
        store=args.store,
        store_path=args.store_path,
        expert_compute=args.expert_compute,
    )
    if args.padded_rows:
        receipt["train_data"] = (
            f"{args.padded_rows} oasst1 rows, padded, attention mask, pads out of the loss"
        )
    text = json.dumps(receipt, indent=2, default=str)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.write("\n")
    print(text)
    if not receipt.get("passed"):  # the receipt says FAIL: so does the exit code
        raise SystemExit(1)


if __name__ == "__main__":
    main()
