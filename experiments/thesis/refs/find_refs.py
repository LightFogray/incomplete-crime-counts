"""Paced Crossref sweep for candidate references (single request at a time)."""
import json
import time
import urllib.parse
import urllib.request

MAIL = "&mailto=research@example.org"
SEL = "&select=DOI,title,issued,container-title,author,volume,page,issue"

JOBS = [
    ("trig", "https://api.crossref.org/journals/1467-9671/works?query.bibliographic="
             + urllib.parse.quote_plus("crime hotspot scale grid") + "&rows=10" + SEL + MAIL),
    ("trig2", "https://api.crossref.org/journals/1467-9671/works?query.bibliographic="
              + urllib.parse.quote_plus("crime data quality uncertainty") + "&rows=10" + SEL + MAIL),
    ("delay", "https://api.crossref.org/works?query.bibliographic="
              + urllib.parse.quote_plus("reporting delay crime data") + "&rows=10"
              + "&filter=from-pub-date:2019-01-01" + SEL + MAIL),
    ("nowcast", "https://api.crossref.org/works?query.bibliographic="
                + urllib.parse.quote_plus("nowcasting incomplete counts") + "&rows=8"
                + "&filter=from-pub-date:2018-01-01" + SEL + MAIL),
    ("maup", "https://api.crossref.org/works?query.bibliographic="
             + urllib.parse.quote_plus("modifiable areal unit problem crime") + "&rows=10"
             + "&filter=from-pub-date:2015-01-01" + SEL + MAIL),
    ("loss", "https://api.crossref.org/works?query.bibliographic="
             + urllib.parse.quote_plus("median regression count data") + "&rows=8"
             + "&filter=from-pub-date:2010-01-01" + SEL + MAIL),
    ("eb", "https://api.crossref.org/works?query.bibliographic="
           + urllib.parse.quote_plus("empirical Bayes small area estimation counts") + "&rows=8"
           + "&filter=from-pub-date:2010-01-01" + SEL + MAIL),
    ("pred", "https://api.crossref.org/works?query.bibliographic="
             + urllib.parse.quote_plus("crime prediction evaluation accuracy") + "&rows=10"
             + "&filter=from-pub-date:2018-01-01" + SEL + MAIL),
]


def get(url, tries=5):
    delay = 20.0
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "thesis-refs/1.0 (mailto:research@example.org)"})
            with urllib.request.urlopen(req, timeout=45) as fh:
                return json.load(fh)
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {i + 1}/{tries}: {exc}", flush=True)
            time.sleep(delay)
            delay = min(delay * 1.6, 120)
    return None


out = {}
for tag, url in JOBS:
    d = get(url)
    if not d:
        print("FAILED", tag, flush=True)
        time.sleep(10)
        continue
    rows = []
    for it in d["message"]["items"]:
        yr = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        rows.append({
            "doi": it.get("DOI"),
            "title": (it.get("title") or [""])[0],
            "year": yr,
            "venue": (it.get("container-title") or [""])[0],
            "volume": it.get("volume"),
            "issue": it.get("issue"),
            "page": it.get("page"),
            "authors": [(a.get("family"), a.get("given")) for a in it.get("author", [])][:4],
        })
    out[tag] = rows
    print("==", tag, flush=True)
    for r in rows:
        print(f"  {r['year']} {r['title'][:74]} | {r['venue'][:30]} | {r['doi']}", flush=True)
    time.sleep(10)

with open("experiments/thesis/refs/candidates.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("done")
