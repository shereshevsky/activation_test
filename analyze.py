"""Text-level fingerprint analysis on the AV's natural-language explanations.

No model inference required. Loads results.json (from roundtrip.py) and computes:

  topical_richness  = unique non-stopword content tokens (>= 4 chars) across
                      an asset's K explanations / K
  generic_ratio     = fraction of all tokens drawn from a small set of
                      "format / genre / stylistic" markers (format, structure,
                      tone, article, blog, marketing, ...)
  top_content_words = the most-frequent content tokens for qualitative inspection

The qualitative inspection is the most useful output -- look at the top
content words for each asset and the categorical separation jumps out.

The bundled GENERIC and STOPWORDS sets are deliberately small; in production
both would be learned from corpus statistics. Treat them as a starting point.
"""
from __future__ import annotations
import argparse
import collections
import json
import re
import statistics


GENERIC = {
    # Genre / format markers the AV emits frequently for filler
    "format", "structure", "tone", "style", "register", "context",
    "article", "blog", "post", "essay", "report", "abstract", "paper",
    "marketing", "corporate", "business", "branding", "advertisement",
    "academic", "scholarly", "educational", "technical",
    "definition", "introduction", "exposition", "narrative",
    "establishes", "establishing", "implying", "suggests", "suggesting",
    "implies", "describing", "discussing", "introducing", "introduces",
    "formal", "informal", "professional", "casual", "literary",
    "structured", "concise", "detailed", "elaborate",
    "describes", "discussion", "communication", "presentation", "framework",
    "structures", "formats", "story", "stories", "explanation", "explanations",
    "reference", "references", "content", "contents",
}

STOPWORDS = {
    "with", "from", "into", "about", "around", "within", "this", "that",
    "these", "those", "their", "there", "where", "which", "while", "would",
    "could", "should", "have", "having", "been", "being", "such", "more",
    "most", "less", "than", "then", "what", "when", "they", "them", "many",
    "much", "some", "other", "another", "between", "during", "after",
    "before", "above", "below", "very", "also", "just", "only", "even",
    "still", "like", "likely", "often", "usually", "rather",
}

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']{2,}")


def tokens(s: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(s)]


def content_tokens(s: str) -> list[str]:
    """Drop stopwords + generic format/genre words. Keep tokens >= 4 chars."""
    return [t for t in tokens(s)
            if len(t) >= 4 and t not in STOPWORDS and t not in GENERIC]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results.json")
    ap.add_argument("--top-n", type=int, default=6,
                    help="How many top content words to display per asset")
    args = ap.parse_args()

    with open(args.results) as f:
        R = json.load(f)

    per_asset = []
    for a in R["assets"]:
        expls: list[str] = a["explanations"]
        all_tokens = [t for e in expls for t in tokens(e)]
        cont_tokens = [t for e in expls for t in content_tokens(e)]
        unique_content = sorted(set(cont_tokens))
        K = len(expls)
        generic_ratio = (sum(1 for t in all_tokens if t in GENERIC)
                         / max(1, len(all_tokens)))
        topical_richness = len(unique_content) / max(1, K)
        cnt = collections.Counter(cont_tokens)
        top_content = cnt.most_common(args.top_n)
        per_asset.append({
            "category": a["category"],
            "item_id": a["item_id"],
            "info_density": a["info_density"],
            "expl_diversity": a["expl_diversity"],
            "topical_richness": topical_richness,
            "generic_ratio": generic_ratio,
            "top_content_words": top_content,
        })

    print("\n========================== PER-ASSET (textual) ==========================")
    print(f"{'category':<22} {'id':>3}  {'density':>7} {'div':>6}  "
          f"{'rich':>5} {'gen':>5}   top content tokens")
    for a in sorted(per_asset, key=lambda x: (x["category"], x["item_id"])):
        top = ", ".join(f"{w}×{n}" for w, n in a["top_content_words"][:5])
        print(f"{a['category']:<22} {a['item_id']:>3}  "
              f"{a['info_density']:+.3f}  {a['expl_diversity']:+.3f}  "
              f"{a['topical_richness']:>5.1f}  {a['generic_ratio']:.3f}   {top}")

    by_cat: dict[str, list[dict]] = {}
    for a in per_asset:
        by_cat.setdefault(a["category"], []).append(a)

    print("\n========================== PER-CATEGORY (textual) =======================")
    print(f"{'category':<22} {'N':>3}   {'rich':>11}  {'generic':>11}")
    for cat in sorted(by_cat):
        arr = by_cat[cat]
        r = [a["topical_richness"] for a in arr]
        g = [a["generic_ratio"] for a in arr]
        rs = statistics.stdev(r) if len(r) > 1 else 0.0
        gs = statistics.stdev(g) if len(g) > 1 else 0.0
        print(f"{cat:<22} {len(arr):>3}   "
              f"{statistics.mean(r):>5.2f}±{rs:.2f}   "
              f"{statistics.mean(g):>5.3f}±{gs:.3f}")


if __name__ == "__main__":
    main()
