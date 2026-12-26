# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Select GLM-5.3 prefix tensors and read routed experts from local safetensors."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
MOE = "model.layers.3.mlp."
EXPERTS = MOE + "experts."
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
LAYERS = 4
AUX_FILES = (
    "LICENSE",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def dequantize(weight: torch.Tensor, scale: torch.Tensor, block: tuple[int, int]):
    """Decode e4m3 * weight_scale_inv in FP32. Bound expansion to one row block."""
    rows, cols = weight.shape
    m, n = block
    if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
        raise ValueError("expected FP8 E4M3 and FP32 inverse scales")
    if scale.shape != ((rows + m - 1) // m, (cols + n - 1) // n):
        raise ValueError("invalid FP8 scale shape")
    if not torch.isfinite(scale).all():
        raise ValueError("nonfinite FP8 scale")
    result = torch.empty_like(weight, dtype=torch.bfloat16)
    for i, chunk in enumerate(weight.split(m)):
        factors = scale[i].repeat_interleave(n)[:cols]
        result[i * m : (i + 1) * m].copy_(chunk.float() * factors)
    return result


class Checkpoint:
    """Read only named tensors, including scale pairs split across shards."""

    def __init__(self, root: Path):
        self.root = root
        self.config = _read_json(root / "config.json")
        self.weights = _read_json(root / INDEX)["weight_map"]
        if self.config["model_type"] != "glm_moe_dsa":
            raise ValueError("expected glm_moe_dsa")
        quant = self.config.get("quantization_config")
        if quant and (quant["quant_method"] != "fp8" or quant["fmt"] != "e4m3"):
            raise ValueError("only BF16 and block FP8 E4M3 checkpoints are supported")

    def tensor(self, name: str) -> torch.Tensor:
        shard = self.weights[name]
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid shard {shard}")
        with safe_open(self.root / shard, framework="pt", device="cpu") as file:
            return file.get_tensor(name)

    def decoded(self, name: str) -> torch.Tensor:
        weight = self.tensor(name)
        scale = name + "_scale_inv"
        if weight.dtype == torch.float8_e4m3fn:
            if scale not in self.weights:
                raise ValueError(f"missing scale for {name}")
            block = self.config["quantization_config"]["weight_block_size"]
            return dequantize(weight, self.tensor(scale), tuple(block))
        if scale in self.weights or weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"unexpected dtype or scale for {name}")
        return weight

    def expert(self, expert_id: int | None, layer: int = 3) -> tuple[torch.Tensor, ...]:
        """Load one global expert or the shared MLP (None) in gate/up/down order."""
        cfg = self.config
        if not cfg["first_k_dense_replace"] <= layer < cfg["num_hidden_layers"]:
            raise ValueError(f"invalid MoE layer {layer}")
        if expert_id is not None and not 0 <= expert_id < cfg["n_routed_experts"]:
            raise ValueError(f"invalid expert {expert_id}")
        prefix = "shared_experts" if expert_id is None else f"experts.{expert_id}"
        h, d = cfg["hidden_size"], cfg["moe_intermediate_size"]
        tensors = tuple(
            self.decoded(f"model.layers.{layer}.mlp.{prefix}.{p}.weight")
            for p in PROJECTIONS
        )
        for tensor, shape in zip(tensors, [(d, h), (d, h), (h, d)], strict=True):
            if tensor.shape != shape or tensor.dtype != torch.bfloat16:
                raise ValueError(f"invalid expert projection for {prefix}")
        return tensors

    def groups(self) -> dict[str, list[str]]:
        cfg = self.config
        if (
            cfg["first_k_dense_replace"] != 3
            or cfg["num_hidden_layers"] < LAYERS
            or cfg["mlp_layer_types"][:LAYERS] != ["dense"] * 3 + ["sparse"]
            or cfg["indexer_types"][:LAYERS] != ["full"] * 3 + ["shared"]
            or cfg["n_shared_experts"] != 1
        ):
            raise ValueError("expected GLM-5.3 three dense layers followed by MoE")
        groups = defaultdict(list)
        for name in (
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
        ):
            groups[name.split(".")[-2]].append(name)
        for name in self.weights:
            if name.startswith(EXPERTS):
                expert = int(name[len(EXPERTS) :].split(".")[0])
                if not 0 <= expert < cfg["n_routed_experts"]:
                    raise ValueError(f"unknown expert {expert}")
                groups[f"expert-{expert:03d}"].append(name)
            elif name.startswith(tuple(f"model.layers.{i}." for i in range(LAYERS))):
                groups["layer-" + name.split(".")[2]].append(name)
        required = {MOE + "gate.weight", MOE + "gate.e_score_correction_bias"}
        for i in range(LAYERS):
            prefix = f"model.layers.{i}."
            required.update(
                prefix + suffix
                for suffix in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "self_attn.o_proj.weight",
                )
            )
            if i < 3:
                required.update(prefix + f"mlp.{p}.weight" for p in PROJECTIONS)
        for i in range(cfg["n_routed_experts"]):
            required.update(f"{EXPERTS}{i}.{p}.weight" for p in PROJECTIONS)
        required.update(f"{MOE}shared_experts.{p}.weight" for p in PROJECTIONS)
        for names in groups.values():
            required.update(names)
            required.update(n.removesuffix("_scale_inv") for n in names)
        missing = required.difference(self.weights)
        if missing:
            raise ValueError(f"missing checkpoint tensor {min(missing)}")
        return dict(groups)

    def export(self, output: Path, *, bf16: bool) -> None:
        groups = self.groups()
        output.mkdir(exist_ok=False)
        mapping = {}
        total = 0
        for group, names in sorted(groups.items()):
            filename = f"model-{group}.safetensors"
            tensors = {}
            for name in names:
                if bf16 and name.endswith("_scale_inv"):
                    continue
                tensor = self.decoded(name) if bf16 else self.tensor(name)
                total += tensor.nbytes
                tensors[name] = tensor
                mapping[name] = filename
            save_file(tensors, output / filename, metadata={"format": "pt"})
        cfg = self.config.copy()
        cfg["num_hidden_layers"] = LAYERS
        cfg["num_nextn_predict_layers"] = 0
        for field in ("mlp_layer_types", "indexer_types"):
            cfg[field] = cfg[field][:LAYERS]
        if bf16:
            cfg.pop("quantization_config", None)
        elif cfg.get("quantization_config"):
            quant = cfg["quantization_config"].copy()
            quant["modules_to_not_convert"] = [
                module
                for module in quant.get("modules_to_not_convert", [])
                if not module.startswith("model.layers.")
                or int(module.split(".")[2]) < LAYERS
            ]
            cfg["quantization_config"] = quant
        for name in AUX_FILES:
            if (self.root / name).is_file():
                shutil.copyfile(self.root / name, output / name)
        _write_json(output / "config.json", cfg)
        _write_json(
            output / INDEX, {"metadata": {"total_size": total}, "weight_map": mapping}
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    checkpoint = Checkpoint(args.source)
    names = [key for group in checkpoint.groups().values() for key in group]
    print(len(names), "source tensors", sorted({checkpoint.weights[k] for k in names}))
    if args.output:
        checkpoint.export(args.output, bf16=args.bf16)


if __name__ == "__main__":
    main()
