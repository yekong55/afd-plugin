# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU oracle for the first GLM-5.3 MoE. No vLLM runtime or CUDA required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from safetensors.torch import load_file, save_file

if __package__:
    from .glm53_weights import INDEX, MOE, Checkpoint
else:  # Standalone pair of scripts beside the staged shards.
    from glm53_weights import INDEX, MOE, Checkpoint


def route(x: torch.Tensor, checkpoint: Checkpoint) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = checkpoint.config
    if (
        cfg["scoring_func"] != "sigmoid"
        or cfg["topk_method"] != "noaux_tc"
        or cfg["n_group"] != 1
        or cfg["topk_group"] != 1
        or not cfg["norm_topk_prob"]
    ):
        raise ValueError("expected normalized single-group noaux_tc sigmoid routing")
    gate = checkpoint.tensor(MOE + "gate.weight")
    bias = checkpoint.tensor(MOE + "gate.e_score_correction_bias")
    scores = F.linear(x.float(), gate.float()).sigmoid()
    ids = (scores + bias.float()).topk(cfg["num_experts_per_tok"], dim=1).indices
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return ids, weights * cfg["routed_scaling_factor"]


def expert_forward(x: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    gate, up, down = weights
    h = F.silu(F.linear(x.float(), gate.float())) * F.linear(x.float(), up.float())
    return F.linear(h, down.float()).bfloat16()


def _reference_mlp(x: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    # Independent single-token GEMVs, explicit SiLU and no owner partition.
    gate, up, down = weights
    g = gate.float() @ x
    return down.float() @ (g * g.sigmoid() * (up.float() @ x))


def verify_moe(
    checkpoint: Checkpoint,
    x: torch.Tensor,
    attention: int,
    *,
    native: dict[str, torch.Tensor] | None = None,
) -> dict[str, float | int]:
    """Compare BF16 expert returns and owner reductions with a token-major oracle."""
    cfg = checkpoint.config
    count = cfg["n_routed_experts"]
    if attention < 1 or count % attention:
        raise ValueError("experts must divide evenly across Attention ranks")
    if x.ndim != 2 or x.size(1) != cfg["hidden_size"] or not x.size(0):
        raise ValueError("expected nonempty [tokens, hidden_size] MoE inputs")
    x = x.bfloat16()
    ids, weights = route(x, checkpoint)
    gate = checkpoint.tensor(MOE + "gate.weight").float()
    bias = checkpoint.tensor(MOE + "gate.e_score_correction_bias").float()
    reference = torch.zeros_like(x, dtype=torch.float32)
    shared = checkpoint.expert(None)
    for i, token in enumerate(x.float()):
        scores = torch.sigmoid(gate @ token)
        selected = (scores + bias).argsort(descending=True)[
            : cfg["num_experts_per_tok"]
        ]
        torch.testing.assert_close(ids[i], selected)
        probs = scores[selected] / scores[selected].sum()
        torch.testing.assert_close(weights[i], probs * cfg["routed_scaling_factor"])
        for expert_id, prob in zip(selected.tolist(), probs, strict=True):
            y = _reference_mlp(token, checkpoint.expert(expert_id))
            reference[i] += prob * y
        reference[i] *= cfg["routed_scaling_factor"]
        reference[i] += _reference_mlp(token, shared)

    owners = torch.zeros((attention, *x.shape), dtype=torch.float32)
    for expert_id in ids.unique().tolist():
        rows, columns = torch.where(ids == expert_id)
        y = expert_forward(x[rows], checkpoint.expert(expert_id))
        owner = expert_id // (count // attention)
        owners[owner, rows] += weights[rows, columns, None] * y.float()
    routed = owners.bfloat16().sum(0)
    output = (routed + expert_forward(x, shared)).float()
    error = output - reference
    relative = (error.norm() / reference.norm().clamp_min(1e-12)).item()
    # Account for BF16 roundings on the expert, owner, combine and residual paths.
    if not torch.isfinite(error).all() or relative > 0.02:
        raise AssertionError(f"MoE relative L2 error {relative} exceeds 2%")
    report = {}
    if native is not None:
        # Native top-k may be unsorted. Preserve each ID's own weight.
        expected_ids, order = native["ids"].sort(1)
        sorted_ids, actual_order = ids.sort(1)
        torch.testing.assert_close(sorted_ids, expected_ids)
        expected_weights = native["weights"].gather(1, order)
        actual_weights = weights.gather(1, actual_order)
        torch.testing.assert_close(
            actual_weights, expected_weights, atol=1e-6, rtol=1e-5
        )
        target = native["y"].float()
        if target.shape != output.shape:
            raise ValueError("native MoE output shape mismatch")
        delta = output - target
        native_l2 = delta.norm(dim=1) / target.norm(dim=1).clamp_min(1e-12)
        if not torch.isfinite(native_l2).all() or native_l2.max() > 0.02:
            raise AssertionError("native MoE token relative L2 error exceeds 2%")
        report = {
            "native_weight_max_abs": (expected_weights - actual_weights)
            .abs()
            .max()
            .item(),
            "native_max_token_relative_l2": native_l2.max().item(),
            "native_max_abs_error": delta.abs().max().item(),
        }
    return {
        **report,
        "tokens": len(x),
        "routes": ids.numel(),
        "active_experts": len(ids.unique()),
        "max_abs_error": error.abs().max().item(),
        "relative_l2": relative,
    }


def verify_export(source: Checkpoint, raw: Checkpoint, decoded: Checkpoint) -> None:
    """Check every copied tensor and independently reproduce block decoding."""
    selected = {n for names in source.groups().values() for n in names}
    if (
        selected != raw.weights.keys()
        or {n for n in selected if not n.endswith("_scale_inv")}
        != decoded.weights.keys()
    ):
        raise ValueError("incorrect four-layer index")
    for target in (raw, decoded):
        index = json.loads((target.root / INDEX).read_text(encoding="utf-8"))
        total = sum(target.tensor(n).nbytes for n in target.weights)
        if total != index["metadata"]["total_size"]:
            raise ValueError(f"incorrect size in {target.root}")
    for name in sorted(selected):
        tensor = source.tensor(name)
        copy = raw.tensor(name)
        if tensor.dtype != copy.dtype or not torch.equal(
            tensor.view(torch.uint8), copy.view(torch.uint8)
        ):
            raise ValueError(f"incorrect raw copy of {name}")
        if name.endswith("_scale_inv"):
            continue
        expected = tensor
        if tensor.dtype == torch.float8_e4m3fn:
            m, n = source.config["quantization_config"]["weight_block_size"]
            scale = source.tensor(name + "_scale_inv")
            rows, cols = tensor.shape
            # Check a block-grid view independently of the exporter's row loop.
            padded = F.pad(tensor.float(), (0, -cols % n, 0, -rows % m))
            blocks = padded.view(scale.size(0), m, scale.size(1), n)
            blocks.mul_(scale[:, None, :, None])
            expected = padded[:rows, :cols].bfloat16()
        actual = decoded.tensor(name)
        if expected.dtype != actual.dtype or not torch.equal(expected, actual):
            raise ValueError(f"incorrect BF16 conversion of {name}")
    print(
        f"Verified {len(selected)} original and {len(decoded.weights)} decoded tensors"
    )


@torch.inference_mode()
def capture_prefix(root: Path, path: Path, prompt: str) -> None:
    """Capture real routing and MoE output from an offline four-layer CPU run."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if path.exists():
        raise FileExistsError(path)
    checkpoint = Checkpoint(root)
    if checkpoint.config["num_hidden_layers"] != 4 or checkpoint.config.get(
        "quantization_config"
    ):
        raise ValueError("use the decoded four-layer BF16 checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    model, info = AutoModelForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"prefix checkpoint load failed: {info}")
    model.eval()
    captured = {}
    width = checkpoint.config["hidden_size"]

    def save_moe(module, inputs, output):
        captured["x"] = inputs[0].reshape(-1, width).clone()
        captured["y"] = output.reshape(-1, width).clone()

    def save_gate(module, inputs, output):
        captured["ids"] = output[2].long().clone()
        captured["weights"] = output[1].float().clone()

    mlp = model.model.layers[3].mlp
    mlp.register_forward_hook(save_moe)
    mlp.gate.register_forward_hook(save_gate)
    logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite prefix logits")
    save_file(captured, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--verify-export", nargs=2, type=Path, metavar=("SOURCE", "RAW")
    )
    parser.add_argument("--attention", type=int, default=16)
    parser.add_argument("--input", type=Path, help="safetensors containing MoE input x")
    parser.add_argument(
        "--capture", type=Path, help="save and compare native CPU activations"
    )
    parser.add_argument("--prompt", default="Check the first routed expert layer.")
    parser.add_argument("--tokens", type=int, default=4)
    args = parser.parse_args()
    checkpoint = Checkpoint(args.checkpoint)
    if args.verify_export:
        source, raw = args.verify_export
        verify_export(Checkpoint(source), Checkpoint(raw), checkpoint)
    native = None
    if args.capture:
        if args.input:
            parser.error("choose --capture or --input")
        capture_prefix(args.checkpoint, args.capture, args.prompt)
    if args.input or args.capture:
        captured = load_file(args.input or args.capture, device="cpu")
        x = captured["x"]
        if set(captured) != {"x"}:
            native = captured
    else:
        x = torch.randn(
            args.tokens,
            checkpoint.config["hidden_size"],
            generator=torch.Generator().manual_seed(53),
        )
    print(json.dumps(verify_moe(checkpoint, x, args.attention, native=native)))


if __name__ == "__main__":
    main()
