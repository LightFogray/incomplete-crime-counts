import json
import subprocess
import sys
import urllib.parse

QUERIES = [
    "reporting delay police recorded crime data",
    "crime nowcasting incomplete records",
    "delayed reporting crime counts correction",
    "modifiable areal unit problem crime",
    "predictive policing hotspot accuracy index",
    "underreporting crime dark figure estimation",
    "negative binomial median regression counts",
    "spatial scale crime concentration grid cell",
]

for q in QUERIES:
    url = ("https://api.crossref.org/works?query.bibliographic="
           + urllib.parse.quote(q) + "&rows=6&select=title,DOI,issued,container-title,author")
    out = subprocess.run(["curl", "-sS", "-m", "60", "-A", "mailto:research@example.org", url],
                         capture_output=True)
    print("===", q)
    try:
        d = json.loads(out.stdout.decode("utf-8"))
    except Exception as e:
        print("  parse fail", e)
        continue
    for it in d["message"]["items"]:
        t = (it.get("title") or [""])[0]
        y = it.get("issued", {}).get("date-parts", [["?"]])[0][0]
        j = (it.get("container-title") or [""])[0]
        au = it.get("author", [{}])
        first = (au[0].get("family", "") if au else "")
        print(f"  {y} {first} | {t[:105]} | {j[:45]} | {it.get('DOI')}")
