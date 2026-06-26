#!/usr/bin/env python3
"""Manual paper search via arXiv API + Semantic Scholar. Prints JSON results."""
import sys, json, time, urllib.parse
import arxiv
import httpx

def search_arxiv(query, max_results=15):
    out = []
    try:
        client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=3)
        search = arxiv.Search(query=query, max_results=max_results,
                              sort_by=arxiv.SortCriterion.Relevance)
        for r in client.results(search):
            out.append({
                "source": "arxiv",
                "title": r.title.strip().replace("\n", " "),
                "authors": [a.name for a in r.authors][:8],
                "year": r.published.year if r.published else None,
                "arxiv_id": r.get_short_id(),
                "pdf_url": r.pdf_url,
                "abstract": r.summary.strip().replace("\n", " "),
            })
    except Exception as e:
        print(f"  [arxiv error: {e}]", file=sys.stderr)
    return out

def search_s2(query, limit=15):
    out = []
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {"query": query, "limit": limit,
              "fields": "title,authors,year,abstract,citationCount,externalIds,openAccessPdf"}
    for attempt in range(4):
        try:
            r = httpx.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1)); continue
            r.raise_for_status()
            data = r.json().get("data", []) or []
            for p in data:
                ext = p.get("externalIds") or {}
                pdf = (p.get("openAccessPdf") or {}).get("url")
                arxiv_id = ext.get("ArXiv")
                if arxiv_id and not pdf:
                    pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                out.append({
                    "source": "semanticscholar",
                    "title": (p.get("title") or "").strip(),
                    "authors": [a.get("name") for a in (p.get("authors") or [])][:8],
                    "year": p.get("year"),
                    "arxiv_id": arxiv_id,
                    "pdf_url": pdf,
                    "citations": p.get("citationCount"),
                    "abstract": (p.get("abstract") or "").strip(),
                })
            break
        except Exception as e:
            print(f"  [s2 error attempt {attempt}: {e}]", file=sys.stderr)
            time.sleep(3)
    return out

if __name__ == "__main__":
    queries = sys.argv[1:]
    all_results = []
    for q in queries:
        print(f"### QUERY: {q}", file=sys.stderr)
        all_results += search_arxiv(q, 12)
        time.sleep(1)
        all_results += search_s2(q, 12)
        time.sleep(1)
    # dedup by normalized title
    seen = {}
    for p in all_results:
        key = "".join(c.lower() for c in (p.get("title") or "") if c.isalnum())[:60]
        if not key:
            continue
        if key not in seen:
            seen[key] = p
        else:
            # merge: prefer record with pdf_url and citations
            if not seen[key].get("pdf_url") and p.get("pdf_url"):
                seen[key]["pdf_url"] = p["pdf_url"]
            if p.get("citations") is not None and seen[key].get("citations") is None:
                seen[key]["citations"] = p["citations"]
            if not seen[key].get("arxiv_id") and p.get("arxiv_id"):
                seen[key]["arxiv_id"] = p["arxiv_id"]
    print(json.dumps(list(seen.values()), indent=2))
