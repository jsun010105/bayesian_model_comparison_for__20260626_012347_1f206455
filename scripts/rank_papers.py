#!/usr/bin/env python3
"""Merge batches, dedup, score by keyword relevance, output ranked list."""
import json, glob, re

papers = []
for f in glob.glob("paper_search_results/batch*.json"):
    papers += json.load(open(f))

# dedup by normalized title
seen = {}
for p in papers:
    key = "".join(c.lower() for c in (p.get("title") or "") if c.isalnum())[:60]
    if not key:
        continue
    if key not in seen:
        seen[key] = p
    else:
        if not seen[key].get("pdf_url") and p.get("pdf_url"):
            seen[key]["pdf_url"] = p["pdf_url"]
        if p.get("citations") is not None and seen[key].get("citations") is None:
            seen[key]["citations"] = p["citations"]
        if not seen[key].get("arxiv_id") and p.get("arxiv_id"):
            seen[key]["arxiv_id"] = p["arxiv_id"]
papers = list(seen.values())

# relevance scoring
KW = {
    "bayes factor": 4, "bayesian model comparison": 4, "model comparison": 2,
    "null hypothesis": 3, "null effect": 4, "null result": 4, "null finding": 4,
    "equivalence test": 3, "nhst": 3, "significance test": 2,
    "ai alignment": 4, "alignment": 2, "misalignment": 3, "alignment faking": 4,
    "sycophan": 3, "jailbreak": 2, "robustness": 2, "intervention": 2,
    "bayesian": 2, "prior": 1, "posterior": 1, "evidence": 1,
    "power analysis": 2, "sensitivity": 1, "reproducib": 2,
    "frequentist": 2, "large language model": 1, "language model": 1,
    "probabilistic programming": 1, "marginal likelihood": 3, "savage-dickey": 4,
}
def score(p):
    text = ((p.get("title") or "") + " " + (p.get("abstract") or "")).lower()
    s = 0
    for kw, w in KW.items():
        if kw in text:
            s += w
    # bonus for having a pdf
    if p.get("pdf_url"):
        s += 1
    return s

for p in papers:
    p["score"] = score(p)

papers.sort(key=lambda p: (-p["score"], -(p.get("citations") or 0)))
json.dump(papers, open("paper_search_results/ranked.json", "w"), indent=2)

print(f"Total unique papers: {len(papers)}\n")
for i, p in enumerate(papers[:45]):
    print(f"[{i:2d}] score={p['score']:2d} cit={p.get('citations','?')} pdf={'Y' if p.get('pdf_url') else 'N'} ({p.get('year')})")
    print(f"     {p.get('title')}")
