"""Run the NLA round trip on activations.parquet and write results.json.

For each row in the parquet:
    AV verbalises the activation vector -> explanation text
    AR reconstructs an activation from the explanation
    cos = cosine similarity (direction-only, both L2-normalised to mse_scale)

Per asset (averaging across the K positions sampled from one item):
    info_density   = mean cos
    info_density_std = std of cos across positions
    expl_diversity = 1 - mean pairwise cos between the K AR-reconstructed
                     vectors of the K explanations (high = AV produced varied
                     descriptions; low = same description across positions)
    above_noise    = info_density - noise_floor

We use HF `model.generate(inputs_embeds=...)` for the AV, not SGLang -- this
avoids the flashinfer/tvm_ffi JIT-compilation chain and lets the script run
out of the box on any CUDA toolchain.

NLA helpers (sidecar parsing, embedding lookup, injection logic, the AR class)
are imported from the vendored nla_inference.py.
"""
from __future__ import annotations
import argparse
import itertools
import json
import os
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch
import pyarrow.parquet as pq

# nla_inference.py is sitting next to this script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM, AutoTokenizer
from nla_inference import (
    load_nla_config,
    resolve_embed_scale,
    normalize_activation,
    inject_at_marked_positions,
    NLACritic,
    EXPLANATION_RE,
)


NOISE_TEXTS = [
    "the quick brown fox jumps over the lazy dog three times in a row",
    "an orange tabby cat sleeps on a windowsill in the afternoon sun",
    "a wooden bench beside a row of tulips at the edge of a small pond",
    "shopping list eggs milk bread tomatoes onions and a bag of rice",
]


def build_av_generator(av_dir: str, device: str, temperature: float, max_new_tokens: int):
    """Returns a closure `generate(activation_vec) -> explanation_str`."""
    print(f"loading AV from {av_dir} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(av_dir, trust_remote_code=True)
    cfg = load_nla_config(av_dir, tok)
    embed_scale = resolve_embed_scale(av_dir)
    model = AutoModelForCausalLM.from_pretrained(
        av_dir, dtype=torch.bfloat16, device_map=device, trust_remote_code=True,
    ).eval()
    print(f"  [AV] d_model={cfg.d_model} inj_scale={cfg.injection_scale} "
          f"embed_scale={embed_scale:.2f}", flush=True)

    def generate(v_raw: np.ndarray) -> str:
        v = torch.as_tensor(np.asarray(v_raw, dtype=np.float32))
        content = cfg.actor_prompt_template.format(injection_char=cfg.injection_char)
        input_ids = tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True,
        )
        ids_t = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            embeds = (model.get_input_embeddings()(ids_t.to(model.device))
                      * embed_scale).float().cpu()
        v_scaled = normalize_activation(v.view(1, -1), cfg.injection_scale)
        injected = inject_at_marked_positions(
            ids_t, embeds, v_scaled,
            cfg.injection_token_id,
            cfg.injection_left_neighbor_id,
            cfg.injection_right_neighbor_id,
        )
        inputs_embeds = injected.to(model.device, dtype=torch.bfloat16)
        attn = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            out_ids = model.generate(
                inputs_embeds=inputs_embeds, attention_mask=attn,
                do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                top_p=1.0, max_new_tokens=max_new_tokens,
                pad_token_id=tok.eos_token_id,
            )
        text = tok.decode(out_ids[0], skip_special_tokens=False)
        m = EXPLANATION_RE.search(text)
        return m.group(1).strip() if m else text

    return generate


def cos(a: np.ndarray, b: np.ndarray) -> float:
    an, bn = np.linalg.norm(a), np.linalg.norm(b)
    if an < 1e-12 or bn < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (an * bn))


def pairwise_mean_cos(vecs: list[np.ndarray]) -> float:
    if len(vecs) < 2:
        return float("nan")
    return float(np.mean([cos(a, b) for a, b in itertools.combinations(vecs, 2)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--av", required=True, help="Path to NLA AV checkpoint dir")
    ap.add_argument("--ar", required=True, help="Path to NLA AR checkpoint dir")
    ap.add_argument("--parquet", default="activations.parquet")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--av-device", default="cuda:0")
    ap.add_argument("--ar-device", default="cuda:1")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="Limit to first N rows (0 = all)")
    args = ap.parse_args()

    av_generate = build_av_generator(
        args.av, args.av_device, args.temperature, args.max_new_tokens,
    )
    print(f"loading AR from {args.ar} on {args.ar_device} ...", flush=True)
    ar = NLACritic(args.ar, device=args.ar_device)

    print(f"reading {args.parquet} ...", flush=True)
    df = pq.read_table(args.parquet).to_pylist()
    if args.limit > 0:
        df = df[: args.limit]
    n_assets = len({(r["category"], r["item_id"]) for r in df})
    print(f"  {len(df)} activations across {n_assets} assets", flush=True)

    # ─── Per-position pass ──────────────────────────────────────────────────
    print("\n=== per-position (AV -> AR) ===", flush=True)
    for i, row in enumerate(df):
        v = np.array(row["activation_vector"], dtype=np.float32)
        t0 = time.time()
        expl = av_generate(v)
        pred = ar.reconstruct(expl).numpy().astype(np.float32)
        mse, c = ar.score(expl, v)
        row["explanation"] = expl
        row["reconstruction"] = pred
        row["cos"] = c
        row["mse"] = mse
        row["t_av"] = time.time() - t0
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1:>3}/{len(df)}] {row['category']}/{row['item_id']}@{row['pos']} "
                  f"cos={c:+.3f}  expl={expl[:80]!r}", flush=True)

    # ─── Noise floor ────────────────────────────────────────────────────────
    print("\ncomputing noise floor ...", flush=True)
    noise_coss: list[float] = []
    for nt in NOISE_TEXTS:
        pred_nt = ar.reconstruct(nt).numpy().astype(np.float32)
        for r in df:
            v = np.array(r["activation_vector"], dtype=np.float32)
            v_n = v / np.linalg.norm(v) * ar.mse_scale
            p_n = pred_nt / np.linalg.norm(pred_nt) * ar.mse_scale
            noise_coss.append(cos(v_n, p_n))
    noise_floor = float(np.mean(noise_coss))
    print(f"  noise_floor cos = {noise_floor:+.4f} "
          f"(N={len(noise_coss)} pairs)", flush=True)

    # ─── Per-asset aggregation ──────────────────────────────────────────────
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in df:
        groups.setdefault((r["category"], r["item_id"]), []).append(r)

    assets: list[dict] = []
    for (cat, item_id), rs in sorted(groups.items()):
        coss = [r["cos"] for r in rs]
        recs = [r["reconstruction"] for r in rs]
        expls = [r["explanation"] for r in rs]
        info_density = float(np.mean(coss))
        info_density_std = float(np.std(coss))
        expl_diversity = 1.0 - pairwise_mean_cos(recs)
        above_noise = max(0.0, info_density - noise_floor)
        poi_score = above_noise * max(0.0, expl_diversity)
        assets.append({
            "category": cat,
            "item_id": item_id,
            "n_positions": len(rs),
            "info_density": info_density,
            "info_density_std": info_density_std,
            "expl_diversity": expl_diversity,
            "above_noise": above_noise,
            "poi_score": poi_score,
            "explanations": expls,
            "first_context": rs[0]["context"],
        })

    # ─── Print + persist ────────────────────────────────────────────────────
    print("\n========================== PER-ASSET ==========================")
    print(f"{'category':<22} {'id':>3} {'density':>8} {'std':>6} {'div':>7} "
          f"{'above-nf':>9} {'PoI':>7}")
    for a in assets:
        print(f"{a['category']:<22} {a['item_id']:>3} "
              f"{a['info_density']:+8.3f} {a['info_density_std']:.3f} "
              f"{a['expl_diversity']:+7.3f} {a['above_noise']:+9.3f} "
              f"{a['poi_score']:+7.3f}")

    by_cat: dict[str, list[dict]] = {}
    for a in assets:
        by_cat.setdefault(a["category"], []).append(a)

    print("\n========================== PER-CATEGORY =======================")
    print(f"{'category':<22} {'N':>3}   {'density':>11}  {'div':>11}  {'above-nf':>10}")
    cat_summary: dict[str, Any] = {}
    for cat in sorted(by_cat):
        arr = by_cat[cat]
        d = [a["info_density"] for a in arr]
        di = [a["expl_diversity"] for a in arr]
        an = [a["above_noise"] for a in arr]
        cat_summary[cat] = {
            "n": len(arr),
            "info_density_mean": float(np.mean(d)),
            "info_density_std": float(np.std(d)),
            "expl_diversity_mean": float(np.mean(di)),
            "above_noise_mean": float(np.mean(an)),
        }
        print(f"{cat:<22} {len(arr):>3}   "
              f"{np.mean(d):+.3f}±{np.std(d):.2f}   "
              f"{np.mean(di):+.3f}±{np.std(di):.2f}   "
              f"{np.mean(an):+.3f}±{np.std(an):.2f}")
    print(f"\nnoise_floor cos = {noise_floor:+.4f}")

    serialisable = [{k: v for k, v in a.items() if k != "reconstruction"} for a in assets]
    with open(args.out, "w") as f:
        json.dump({
            "noise_floor": noise_floor,
            "categories": cat_summary,
            "assets": serialisable,
        }, f, indent=2)
    print(f"\nresults -> {args.out}")


if __name__ == "__main__":
    main()
