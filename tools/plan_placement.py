#!/usr/bin/env python3
"""Plan contiguous transformer-block ranges from node capability JSON profiles."""
import argparse
import json


def plan(nodes, layers, model_bytes, hidden, prompt_tokens, link_gbs, reserve):
    per_layer = model_bytes / layers
    activation_bytes = prompt_tokens * hidden * 4
    link_ms = activation_bytes / (link_gbs * 1e9) * 1000 if link_gbs > 0 else float("inf")
    best = None

    def visit(node_i, start, stages, max_stage_ms):
        nonlocal best
        if node_i == len(nodes):
            if start == layers and (best is None or max_stage_ms < best[0]):
                best = (max_stage_ms, stages[:])
            return
        node = nodes[node_i]
        memory_limit = int(node["available_memory_bytes"] * reserve)
        max_fit = min(layers - start, int(memory_limit // per_layer))
        min_left = len(nodes) - node_i - 1
        for count in range(1, max_fit + 1):
            end = start + count
            if layers - end < min_left:
                continue
            stage_compute = count * node["gpt2_c_attn_ms"]
            stage_ms = stage_compute + (link_ms if node_i < len(nodes) - 1 else 0)
            if best and max(max_stage_ms, stage_ms) >= best[0]:
                continue
            stages.append({"host": node.get("hostname", f"node{node_i}"),
                           "first_layer": start, "last_layer_exclusive": end,
                           "layers": count, "estimated_weight_bytes": int(count * per_layer),
                           "estimated_stage_ms": stage_ms})
            visit(node_i + 1, end, stages, max(max_stage_ms, stage_ms))
            stages.pop()

    visit(0, 0, [], 0.0)
    if best is None:
        raise ValueError("No feasible split: insufficient aggregate RAM or too many nodes for layer count")
    return {"layers": layers, "model_bytes": model_bytes, "estimated_pipeline_stage_ms": best[0],
            "activation_bytes_per_hop": activation_bytes, "stages": best[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profiles", nargs="+", help="JSON files produced by node_profile")
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--model-bytes", type=int, required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--prompt-tokens", type=int, default=1)
    ap.add_argument("--link-gbs", type=float, default=1.0)
    ap.add_argument("--memory-fraction", type=float, default=0.8)
    args = ap.parse_args()
    nodes = [json.load(open(path, encoding="utf-8")) for path in args.profiles]
    result = plan(nodes, args.layers, args.model_bytes, args.hidden,
                  args.prompt_tokens, args.link_gbs, args.memory_fraction)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
