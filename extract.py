"""Extract layer-K hidden-state activations from a base LLM over the corpus.

Writes a parquet with one row per (category, item_id, position):
    category, item_id, pos, context, norm, n_tokens, activation_vector

The activation_vector column is a list[float] of length d_model (3584 for
Qwen-2.5-7B). Positions are spaced through each text after skipping the first
SKIP_FIRST tokens (the residual stream needs a few tokens to accumulate signal).
"""
from __future__ import annotations
import argparse
import numpy as np
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus import CORPUS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct",
                    help="HF id or local path to the base LLM")
    ap.add_argument("--layer", type=int, default=20,
                    help="Hidden-state layer to extract (default: 20, ~2/3 depth for Qwen-7B)")
    ap.add_argument("--positions-per-item", type=int, default=6)
    ap.add_argument("--skip-first", type=int, default=10,
                    help="Skip the first N token positions (residual stream warm-up)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="activations.parquet")
    args = ap.parse_args()

    print(f"loading {args.base} on {args.device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map=args.device,
    ).eval()
    print(f"  hidden_size={model.config.hidden_size}, "
          f"n_layers={model.config.num_hidden_layers}", flush=True)
    assert 0 <= args.layer < model.config.num_hidden_layers, \
        f"layer {args.layer} out of range"

    rows: list[dict] = []
    for category, items in CORPUS.items():
        for item_id, text in enumerate(items):
            ids = tok(text, return_tensors="pt").to(args.device)
            n = ids.input_ids.shape[1]
            with torch.inference_mode():
                out = model(**ids, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[args.layer][0]   # [seq, d_model]
            cand = list(range(args.skip_first, n - 1))
            if not cand:
                print(f"  SKIP {category}/{item_id}: only {n} tokens", flush=True)
                continue
            if len(cand) <= args.positions_per_item:
                positions = cand
            else:
                step = len(cand) / args.positions_per_item
                positions = [cand[int(i * step)] for i in range(args.positions_per_item)]
            for p in positions:
                v = h[p].float().cpu().numpy()      # fp32 [d_model]
                ctx_window = tok.decode(ids.input_ids[0, max(0, p - 6):p + 1])
                rows.append({
                    "category": category,
                    "item_id": int(item_id),
                    "pos": int(p),
                    "context": ctx_window,
                    "norm": float(np.linalg.norm(v)),
                    "n_tokens": int(n),
                    "activation_vector": v.tolist(),
                })
            print(f"  {category}/{item_id}: n_tok={n}, positions={positions}", flush=True)

    print(f"writing {len(rows)} rows to {args.out}", flush=True)
    pq.write_table(pa.Table.from_pylist(rows), args.out)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
