"""S0 -- field checks and anomaly census for NYPD Complaint Data Historic.

Reads the raw CSV produced by fetch_nyc.py (which may or may not have a header:
the downloader's header logic depends on whether the file existed at start-up),
normalises it, and writes:

  data/nyc_complaints.parquet   tidy frame, one row per complaint
  data/s0_qc.json               machine-readable QC numbers
  S0_FIELD_QC.md                human-readable report

Nothing downstream should read the raw CSV directly.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

COLS = [
    ":id",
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

NYC_BBOX = (-74.30, 40.45, -73.65, 41.00)  # lon_min, lat_min, lon_max, lat_max


def load_raw(path: str) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=1, header=None, dtype=str)
    has_header = str(head.iloc[0, 0]).strip() == ":id"
    df = pd.read_csv(path, header=0 if has_header else None, dtype=str, low_memory=False)
    if not has_header:
        df.columns = COLS[: df.shape[1]]
    return df


def to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.str.slice(0, 10), format="%Y-%m-%d", errors="coerce")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/nyc_complaints_2019plus.csv")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_raw(args.raw)
    n_raw = len(df)
    qc: dict[str, object] = {"n_rows_raw": int(n_raw)}

    df["fr_dt"] = to_date(df["cmplnt_fr_dt"])
    df["to_dt"] = to_date(df["cmplnt_to_dt"])
    df["rpt_dt"] = to_date(df["rpt_dt"])
    df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["pct"] = pd.to_numeric(df["addr_pct_cd"], errors="coerce").astype("Int64")
    df["ky"] = pd.to_numeric(df["ky_cd"], errors="coerce").astype("Int64")

    # --- duplicates -------------------------------------------------------
    dup_num = df["cmplnt_num"].duplicated().sum()
    dup_id = df[":id"].duplicated().sum()
    qc["dup_cmplnt_num"] = int(dup_num)
    qc["dup_row_id"] = int(dup_id)
    df = df.drop_duplicates(subset=[":id"], keep="first")

    # --- date sanity ------------------------------------------------------
    qc["missing_fr_dt"] = int(df["fr_dt"].isna().sum())
    qc["missing_rpt_dt"] = int(df["rpt_dt"].isna().sum())
    delay = (df["rpt_dt"] - df["fr_dt"]).dt.days.astype("Float64")
    df["delay_days"] = delay
    qc["negative_delay"] = int((delay < 0).sum())
    qc["delay_gt_365"] = int((delay > 365).sum())
    qc["delay_gt_1825"] = int((delay > 1825).sum())
    qc["delay_quantiles"] = {
        str(q): float(np.nanquantile(delay.astype(float), q)) for q in (0.5, 0.75, 0.9, 0.95, 0.99)
    }
    qc["delay_mean"] = float(np.nanmean(delay.astype(float)))
    qc["share_delay_0"] = float((delay == 0).mean())
    qc["share_delay_gt_7"] = float((delay > 7).mean())
    qc["share_delay_gt_30"] = float((delay > 30).mean())

    # occurrence window (which dates are covered by this extract)
    qc["fr_dt_min"] = str(df["fr_dt"].min().date())
    qc["fr_dt_max"] = str(df["fr_dt"].max().date())
    qc["rpt_dt_min"] = str(df["rpt_dt"].min().date())
    qc["rpt_dt_max"] = str(df["rpt_dt"].max().date())
    qc["before_2019"] = int((df["fr_dt"] < "2019-01-01").sum())

    # --- time-of-day ------------------------------------------------------
    tm = df["cmplnt_fr_tm"].fillna("")
    qc["missing_fr_tm"] = int((tm == "").sum())
    qc["fr_tm_midnight"] = int((tm == "00:00:00").sum())
    qc["fr_tm_share_midnight"] = float((tm == "00:00:00").mean())
    # the impossible-because-blank sentinel shows up as a to-date earlier than from-date
    qc["missing_to_dt"] = int(df["to_dt"].isna().sum())

    # --- geography --------------------------------------------------------
    bad_geo = (
        df["lat"].isna()
        | df["lon"].isna()
        | (df["lat"] < NYC_BBOX[1])
        | (df["lat"] > NYC_BBOX[3])
        | (df["lon"] < NYC_BBOX[0])
        | (df["lon"] > NYC_BBOX[2])
    )
    qc["missing_or_bad_coords"] = int(bad_geo.sum())
    qc["missing_or_bad_coords_share"] = float(bad_geo.mean())
    qc["n_precincts"] = int(df["pct"].nunique())

    # --- categories -------------------------------------------------------
    vc_law = df["law_cat_cd"].fillna("(null)").value_counts()
    qc["law_cat"] = {str(k): int(v) for k, v in vc_law.items()}
    vc_ofns = df["ofns_desc"].fillna("(null)").value_counts()
    qc["n_offence_types"] = int(len(vc_ofns))
    qc["top_offences"] = {str(k): int(v) for k, v in vc_ofns.head(25).items()}
    qc["share_felony"] = float((df["law_cat_cd"] == "FELONY").mean())
    qc["suffixed_cmplnt_num"] = int(df["cmplnt_num"].str.contains(r"[A-Za-z]", na=False).sum())

    # --- delay by offence (first look at heterogeneity) -------------------
    big = vc_ofns.head(12).index
    sub = df[df["ofns_desc"].isin(big)]
    by_ofns = (
        sub.groupby("ofns_desc")["delay_days"]
        .agg(["count", "median", "mean", lambda s: float((s > 7).mean())])
        .rename(columns={"<lambda_0>": "share_gt_7"})
        .sort_values("count", ascending=False)
    )

    # --- write ------------------------------------------------------------
    keep = [
        ":id",
        "cmplnt_num",
        "fr_dt",
        "to_dt",
        "rpt_dt",
        "delay_days",
        "ofns_desc",
        "law_cat_cd",
        "ky",
        "pd_desc",
        "boro_nm",
        "pct",
        "lat",
        "lon",
        "prem_typ_desc",
        "juris_desc",
    ]
    out = df[keep].copy()
    out = out[out["fr_dt"].notna() & out["rpt_dt"].notna()]
    out.to_parquet(os.path.join(args.out, "nyc_complaints.parquet"), index=False)
    qc["n_rows_clean"] = int(len(out))

    with open(os.path.join(args.out, "s0_qc.json"), "w", encoding="utf-8") as fh:
        json.dump(qc, fh, indent=2, ensure_ascii=False, default=str)

    lines = [
        "# S0 — 字段核验与异常普查（NYPD Complaint Data Historic）",
        "",
        f"来源：`data.cityofnewyork.us/resource/qgea-i56i`，抽取条件 `rpt_dt >= 2019-01-01`。",
        f"原始行数 **{n_raw:,}**，去重后 **{len(out):,}**。",
        "",
        "## 1. 关键字段",
        "",
        "| 字段 | 含义 | 可用性 |",
        "|---|---|---|",
        "| `cmplnt_fr_dt` | 案发日期 | 缺失 "
        f"{qc['missing_fr_dt']:,} |",
        f"| `cmplnt_fr_tm` | 案发时刻 | 缺失 {qc['missing_fr_tm']:,}，零时 {qc['fr_tm_midnight']:,}"
        f"（{qc['fr_tm_share_midnight']:.1%}）|",
        f"| `rpt_dt` | 报案日期 | 缺失 {qc['missing_rpt_dt']:,} |",
        f"| `latitude`/`longitude` | 坐标 | 缺失或越界 {qc['missing_or_bad_coords']:,}"
        f"（{qc['missing_or_bad_coords_share']:.2%}）|",
        f"| `addr_pct_cd` | 警区 | {qc['n_precincts']} 个不同值 |",
        "",
        "## 2. 延迟分布（rpt_dt − fr_dt，天）",
        "",
        f"- 均值 **{qc['delay_mean']:.1f}** 天，中位 **{qc['delay_quantiles']['0.5']:.0f}** 天",
        f"- 当天报案 **{qc['share_delay_0']:.1%}**，>7 天 **{qc['share_delay_gt_7']:.1%}**，"
        f">30 天 **{qc['share_delay_gt_30']:.1%}**",
        f"- 分位：p75 {qc['delay_quantiles']['0.75']:.0f} / p90 {qc['delay_quantiles']['0.9']:.0f} / "
        f"p95 {qc['delay_quantiles']['0.95']:.0f} / p99 {qc['delay_quantiles']['0.99']:.0f} 天",
        "",
        "| 案件类型 | n | 中位延迟 | 均值延迟 | >7 天比例 |",
        "|---|---|---|---|---|",
    ]
    for name, row in by_ofns.iterrows():
        lines.append(
            f"| {name} | {int(row['count']):,} | {row['median']:.0f} | {row['mean']:.1f} | {row['share_gt_7']:.1%} |"
        )
    lines += [
        "",
        "## 3. 异常",
        "",
        f"- 报案日期早于案发日期（负延迟）：**{qc['negative_delay']:,}** 行"
        f"（{qc['negative_delay'] / max(n_raw, 1):.2%}）",
        f"- 延迟 >365 天：**{qc['delay_gt_365']:,}**；>1825 天：**{qc['delay_gt_1825']:,}**",
        f"- 重复 `cmplnt_num`：**{qc['dup_cmplnt_num']:,}**；重复 `:id`：**{qc['dup_row_id']:,}**",
        f"- `cmplnt_num` 带字母后缀（如 `206570261H1`）：**{qc['suffixed_cmplnt_num']:,}**",
        f"- 案发日期早于 2019（迟报的老案件）：**{qc['before_2019']:,}**",
        f"- 案发时间缺失 {qc['missing_fr_tm']:,}，其中记为 00:00:00 的 {qc['fr_tm_midnight']:,}"
        f"（{qc['fr_tm_share_midnight']:.1%}）——**不能当作真实零点**",
        "",
        "## 4. 覆盖窗口",
        "",
        f"- 案发日期：{qc['fr_dt_min']} → {qc['fr_dt_max']}",
        f"- 报案日期：{qc['rpt_dt_min']} → {qc['rpt_dt_max']}",
        f"- 罪名数：{qc['n_offence_types']}；重罪占比 {qc['share_felony']:.1%}",
        "",
        "## 5. 对后续步骤的直接影响",
        "",
        "1. **零时不是真零点**：`00:00:00` 表示时刻未知，做逐小时分析必须把它们当成缺失，"
        "否则会产生一个虚假的午夜高峰。",
        "2. **负延迟必须剔除或截断**：它们来自案发日期录入错误，会破坏延迟分布。",
        "3. **延迟跨度大**：p99 达 "
        f"{qc['delay_quantiles']['0.99']:.0f} 天，说明\"最终记录\"本身也有尾巴，"
        "回放窗口需要留出足够长的成熟期。",
        "4. **坐标缺失 "
        f"{qc['missing_or_bad_coords_share']:.2%}**：空间单元聚合时必须显式处理，不能静默丢点。",
        "",
    ]
    with open("S0_FIELD_QC.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(json.dumps({k: v for k, v in qc.items() if not isinstance(v, dict)}, indent=2, default=str))
    print("wrote", os.path.join(args.out, "nyc_complaints.parquet"), "and S0_FIELD_QC.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
