"""Fetch the four small, real sources Chapter 13 works with, and record where each came from.

1. Wikipedia: plain-text extracts of the articles in three categories (CC BY-SA 4.0), with revision ids.
2. Wikidata: refrigerants with a global warming potential, as structured rows (CC0).
3. FineWeb sample-10BT: 3,000 raw web documents (ODC-By 1.0), via the Hugging Face dataset viewer API.
4. FineWeb-Edu Llama 3 annotations: 3,000 documents with 0-5 educational scores (ODC-By 1.0).
Everything lands in data/ with a manifest.json. Run once; later scripts read the cache.
Usage: python fetch_sources.py
"""
import json, time, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "data"
UA = {"User-Agent": "SLMHandbookLabs/0.1 (book companion code; contact via repository)"}


def get(url, params=None, headers=None, tries=4):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            return json.loads(urllib.request.urlopen(req, timeout=60).read())
        except Exception as e:  # rate limits and timeouts: back off and retry
            print(f"  retry {i + 1} after {type(e).__name__}")
            time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def wikipedia(categories, per_cat=80):
    api = "https://en.wikipedia.org/w/api.php"
    titles = []
    for cat in categories:
        r = get(api, {"action": "query", "list": "categorymembers", "cmtitle": f"Category:{cat}",
                      "cmnamespace": 0, "cmlimit": per_cat, "format": "json"})
        titles += [m["title"] for m in r["query"]["categorymembers"]]
    docs = []
    for t in dict.fromkeys(titles):
        r = get(api, {"action": "query", "prop": "extracts|revisions", "explaintext": 1, "rvprop": "ids",
                      "titles": t, "format": "json", "formatversion": 2})
        p = r["query"]["pages"][0]
        if p.get("extract"):
            docs.append({"id": f"wiki:{p['pageid']}", "source": "wikipedia", "title": t,
                         "revid": p["revisions"][0]["revid"], "licence": "CC BY-SA 4.0", "text": p["extract"]})
        time.sleep(0.2)
    return docs


def wikidata():
    q = """SELECT ?item ?itemLabel (MAX(?g) AS ?gwp) (SAMPLE(?f) AS ?formula) WHERE {
      ?item wdt:P2565 ?g . OPTIONAL { ?item wdt:P274 ?f }
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }
      GROUP BY ?item ?itemLabel"""
    r = get("https://query.wikidata.org/sparql", {"query": q}, {"Accept": "application/sparql-results+json"})
    return [{"qid": b["item"]["value"].rsplit("/", 1)[-1], "label": b["itemLabel"]["value"],
             "gwp": float(b["gwp"]["value"]), "formula": b.get("formula", {}).get("value")}
            for b in r["results"]["bindings"]]


def viewer(dataset, config, n, stride=1, page=100):
    rows = []
    for off in range(0, n * stride, page * stride):
        r = get("https://datasets-server.huggingface.co/rows",
                {"dataset": dataset, "config": config, "split": "train", "offset": off, "length": page})
        rows += [x["row"] for x in r["rows"]]
        time.sleep(0.5)
    return rows[:n]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    manifest = {"fetched": time.strftime("%Y-%m-%d %H:%M %Z")}
    wiki = wikipedia(["Elevators", "Heating, ventilation, and air conditioning", "Refrigerants"])
    (OUT / "wikipedia.jsonl").write_text("".join(json.dumps(d) + "\n" for d in wiki))
    wd = wikidata()
    (OUT / "wikidata_refrigerants.json").write_text(json.dumps(wd, indent=1))
    web = viewer("HuggingFaceFW/fineweb", "sample-10BT", 3000)
    (OUT / "fineweb_sample.jsonl").write_text("".join(json.dumps({"id": r["id"], "url": r["url"], "dump": r["dump"], "text": r["text"]}) + "\n" for r in web))
    ann = viewer("HuggingFaceFW/fineweb-edu-llama3-annotations", "default", 3000, stride=7)
    (OUT / "edu_annotations.jsonl").write_text("".join(json.dumps({"text": r["text"], "score": r["score"]}) + "\n" for r in ann))
    manifest.update({"wikipedia_articles": len(wiki), "wikidata_rows": len(wd), "fineweb_docs": len(web),
                     "edu_annotations": len(ann),
                     "licences": {"wikipedia": "CC BY-SA 4.0", "wikidata": "CC0 1.0",
                                  "fineweb": "ODC-By 1.0 (plus Common Crawl terms of use)",
                                  "edu_annotations": "ODC-By 1.0"}})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
