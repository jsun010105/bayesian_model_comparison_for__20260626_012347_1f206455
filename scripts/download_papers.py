#!/usr/bin/env python3
"""Download selected papers by normalized-title key from ranked.json."""
import json, re, sys, time, os
import httpx

papers = json.load(open("paper_search_results/ranked.json"))
by_key = {}
for p in papers:
    key = "".join(c.lower() for c in (p.get("title") or "") if c.isalnum())[:60]
    by_key[key] = p

def slug(t):
    t = re.sub(r"[^a-zA-Z0-9 ]", "", t).strip().lower()
    return re.sub(r"\s+", "_", t)[:55]

# list of (filename_prefix, title-substring) to select
SELECT = [json.loads(l) for l in open("selection.jsonl")] if os.path.exists("selection.jsonl") else []

def find(substr):
    sub = "".join(c.lower() for c in substr if c.isalnum())
    for k, p in by_key.items():
        title_key = "".join(c.lower() for c in (p.get("title") or "") if c.isalnum())
        if sub in title_key:
            return p
    return None

headers = {"User-Agent": "Mozilla/5.0 (research paper downloader)"}
results = []
for item in SELECT:
    substr = item["match"]
    p = find(substr)
    if not p:
        print(f"NOTFOUND: {substr}")
        results.append({"match": substr, "status": "notfound"})
        continue
    url = p.get("pdf_url")
    if not url:
        print(f"NOPDF: {p['title']}")
        results.append({"title": p["title"], "status": "nopdf"})
        continue
    fn = f"papers/{slug(p['title'])}.pdf"
    if os.path.exists(fn) and os.path.getsize(fn) > 10000:
        print(f"EXISTS: {fn}")
        results.append({"title": p["title"], "file": fn, "status": "exists"})
        continue
    try:
        with httpx.Client(follow_redirects=True, timeout=60, headers=headers) as c:
            r = c.get(url)
            r.raise_for_status()
            data = r.content
        if data[:4] != b"%PDF":
            print(f"NOTPDF({len(data)}b): {p['title']} url={url}")
            results.append({"title": p["title"], "status": "notpdf", "url": url})
            continue
        open(fn, "wb").write(data)
        print(f"OK ({len(data)//1024}KB): {fn}")
        results.append({"title": p["title"], "file": fn, "status": "ok",
                        "authors": p.get("authors"), "year": p.get("year"),
                        "arxiv_id": p.get("arxiv_id"), "url": url,
                        "abstract": p.get("abstract"), "citations": p.get("citations")})
    except Exception as e:
        print(f"FAIL: {p['title']} :: {e}")
        results.append({"title": p["title"], "status": "fail", "err": str(e), "url": url})
    time.sleep(1)

json.dump(results, open("papers/download_log.json", "w"), indent=2)
print(f"\nDownloaded OK: {sum(1 for r in results if r['status'] in ('ok','exists'))}/{len(SELECT)}")
