"""Fetch NYPD Complaint Data Historic (qgea-i56i) for the nowcasting study.

Filter: rpt_dt >= 2019-01-01.  Rationale: every complaint with an occurrence date
in the study window has rpt_dt >= cmplnt_fr_dt, so filtering on the *report* date
captures (a) all incidents that occurred in 2019+, and (b) late reports filed in
2019+ for older incidents -- which is exactly what a historical replay needs.

Pagination is keyset on Socrata's internal `:id` (unique, monotonically appended),
so pages never shift under us even while the dataset is being updated.

Usage:
    python fetch_nyc.py --out data/nyc_complaints_2019plus.csv
    python fetch_nyc.py --out ... --max-pages 2      # smoke test
Resume: re-running continues from the last `:id` recorded in <out>.state.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import requests

BASE = "https://data.cityofnewyork.us/resource/qgea-i56i.json"

FIELDS = [
    "cmplnt_num",
    "cmplnt_fr_dt",
    "cmplnt_fr_tm",
    "cmplnt_to_dt",
    "rpt_dt",
    "ofns_desc",
    "law_cat_cd",
    "ky_cd",
    "pd_desc",
    "boro_nm",
    "addr_pct_cd",
    "latitude",
    "longitude",
    "prem_typ_desc",
    "juris_desc",
]
SELECT = ",".join(FIELDS)
WHERE = "rpt_dt >= '2019-01-01T00:00:00'"

PAGE = 20_000


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "crime-nowcast-research/1.0"})
    return s


def get_page(s: requests.Session, last_id: str | None, limit: int, tries: int = 8) -> list[dict]:
    where = WHERE if last_id is None else f"{WHERE} AND :id > '{last_id}'"
    params = {
        "$select": f":id,{SELECT}",
        "$where": where,
        "$order": ":id",
        "$limit": str(limit),
    }
    delay = 3.0
    for attempt in range(tries):
        try:
            r = s.get(BASE, params=params, timeout=600)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"status {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            print(f"    retry {attempt + 1}/{tries} after {type(exc).__name__}: {exc}", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 60)
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pages", type=int, default=0, help="0 = no limit (smoke test otherwise)")
    ap.add_argument("--page", type=int, default=PAGE)
    args = ap.parse_args()

    state_path = args.out + ".state.json"
    last_id = None
    n_rows = 0
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as fh:
            st = json.load(fh)
        last_id = st.get("last_id")
        n_rows = st.get("n_rows", 0)
        print(f"resume from :id={last_id}, {n_rows} rows already written", flush=True)

    header = [":id"] + FIELDS
    new_file = not os.path.exists(args.out)
    s = session()
    t0 = time.time()
    pages = 0

    with open(args.out, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(header)
        while True:
            rows = get_page(s, last_id, args.page)
            if not rows:
                break
            for row in rows:
                writer.writerow([row.get(k, "") for k in header])
            fh.flush()  # one page at a time: a crash mid-page re-fetches the page (dup rows, dropped at load)
            os.fsync(fh.fileno())
            pages += 1
            n_rows += len(rows)
            last_id = rows[-1][":id"]
            with open(state_path, "w", encoding="utf-8") as st_fh:
                json.dump({"last_id": last_id, "n_rows": n_rows}, st_fh)
            rate = n_rows / max(time.time() - t0, 1e-9)
            print(
                f"  page {pages}: +{len(rows)} rows, total {n_rows:,} "
                f"({rate:,.0f} rows/s, last fr_dt={rows[-1].get('cmplnt_fr_dt','')[:10]})",
                flush=True,
            )
            if args.max_pages and pages >= args.max_pages:
                print("stopped at --max-pages", flush=True)
                break
            time.sleep(0.2)

    print(f"done: {n_rows:,} rows -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
