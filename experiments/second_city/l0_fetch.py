"""E4: a second agency. Los Angeles County Sheriff's Department incident data.

The LA County Sheriff publishes Part I and II incidents with both the date the
incident occurred and the date it was reported, plus coordinates and the station
that filed it. That is the same pair of dates New York gives, from a different
records system, a different agency and a different jurisdiction.

Outputs
    data/lasd.parquet        one row per incident
    data/lasd_fetch.json     what was pulled
"""
import json
import os
import time
import urllib.parse
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

URL = ("https://services.arcgis.com/RmCCgQtiZLDCtblq/arcgis/rest/services/"
       "PART_I_AND_II_CRIMES-YTD/FeatureServer/0/query")
FIELDS = ["INCIDENT_DATE", "INCIDENT_REPORTED_DATE", "CATEGORY", "STAT_DESC",
          "UNIT_NAME", "REPORTING_DISTRICT", "LONGITUDE", "LATITUDE", "INCIDENT_ID"]


def fetch_page(offset, n=2000, tries=4):
    q = {"where": "1=1", "outFields": ",".join(FIELDS), "returnGeometry": "false",
         "resultOffset": offset, "resultRecordCount": n, "orderByFields": "OBJECTID",
         "f": "json"}
    url = URL + "?" + urllib.parse.urlencode(q)
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research"})
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            if "features" not in d:
                raise RuntimeError(str(d)[:200])
            return [f["attributes"] for f in d["features"]]
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 + 3 * i)


def main():
    rows, off = [], 0
    while True:
        page = fetch_page(off)
        rows += page
        print(f"offset {off} got {len(page)} total {len(rows)}", flush=True)
        if len(page) < 2000:
            break
        off += 2000
        time.sleep(0.4)
    df = pd.DataFrame(rows)
    for c in ("INCIDENT_DATE", "INCIDENT_REPORTED_DATE"):
        df[c] = pd.to_datetime(df[c], unit="ms", errors="coerce")
    df["delay_days"] = (df["INCIDENT_REPORTED_DATE"].dt.normalize()
                        - df["INCIDENT_DATE"].dt.normalize()).dt.days
    df.to_parquet(os.path.join(DATA, "lasd.parquet"), index=False)
    meta = {"rows": int(len(df)),
            "columns": list(df.columns),
            "first_incident": str(df["INCIDENT_DATE"].min()),
            "last_incident": str(df["INCIDENT_DATE"].max()),
            "first_report": str(df["INCIDENT_REPORTED_DATE"].min()),
            "last_report": str(df["INCIDENT_REPORTED_DATE"].max()),
            "stations": int(df["UNIT_NAME"].nunique()),
            "delay_median": float(df["delay_days"].median()),
            "share_same_day": float((df["delay_days"] == 0).mean()),
            "share_negative": float((df["delay_days"] < 0).mean()),
            "share_gt30": float((df["delay_days"] > 30).mean())}
    with open(os.path.join(DATA, "lasd_fetch.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
