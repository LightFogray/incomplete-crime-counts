"""Apply the corrections found by claim_check.py, asserting each target is unique."""
import io

P = "MANUSCRIPT_v0.md"
s = io.open(P, encoding="utf-8", newline=None).read()
edits = []


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:60])
    s = s.replace(old, new)
    edits.append((old[:50], new[:50]))


# --- 3.1 sample arithmetic, recomputed by sample_audit.py
rep("which removes 46 records, and its delay must fall inside the 30-day correction\n"
    "horizon, which removes a further 141,257; the estimator sample is therefore\n"
    "3,409,550 records.",
    "which removes 28 records, and its delay must fall inside the 30-day correction\n"
    "horizon, which removes a further 143,026; the estimator sample is therefore\n"
    "3,407,799 records.")

# --- Table 2: 0.205459 rounds to 0.205
rep("| | 3 | 0.137 | 0.206 | **0.135** | −1.0% |",
    "| | 3 | 0.137 | 0.205 | **0.135** | −1.0% |")
rep("from 0.137 to 0.206 at lag 3 (+50.4%)", "from 0.137 to 0.205 at lag 3 (+50.4%)")

# --- Table 5 bias column, three-window means from w2_budget.csv
rep("| Reconstruct 1 day | 22.533 | +7.1% | −5.09 |", "| Reconstruct 1 day | 22.533 | +7.1% | −8.01 |")
rep("| Reconstruct 2 days | 22.094 | +8.9% | −1.64 |", "| Reconstruct 2 days | 22.094 | +8.9% | −5.17 |")
rep("| Reconstruct 3 days | 21.934 | +9.6% | +0.80 |", "| Reconstruct 3 days | 21.934 | +9.6% | −3.06 |")
rep("the bias, from −14.0 to −5.1 incidents per precinct-week, because the same\n"
    "correction that fills missing incidents also repairs a stale growth factor.",
    "the bias, from −14.0 to −3.1 incidents per precinct-week, because the same\n"
    "correction that fills missing incidents also repairs a stale growth factor.")

# --- Table 8, from the current lasd_scale.csv (deterministic under rerun)
rep("| grid, lag 0 | 2,976 | 0.02 | 0.0249 | +73.5% | -0.4% | +76.7% |",
    "| grid, lag 0 | 2,976 | 0.02 | 0.0249 | +73.6% | -0.2% | +76.6% |")
rep("| grid, lag 7 | 2,976 | 0.005 | 0.0051 | +88.2% | 0.0% | +88.2% |",
    "| grid, lag 7 | 2,976 | 0.005 | 0.0051 | +87.9% | 0.0% | +88.0% |")
rep("error by 73.5% and the median is inert, at 0.4% below the visible count.",
    "error by 73.6% and the median is inert, at 0.2% below the visible count.")

# --- 6.4 coordinate duplication, recomputed by sample_audit.py
rep("99.1% of records\n"
    "share a coordinate with at least one other record, and the most frequent\n"
    "coordinate carries 8,625 complaints, over 178,487 distinct coordinates.",
    "99.4% of records\n"
    "share a coordinate with at least one other record, and the most frequent\n"
    "coordinate carries 8,625 complaints, over 154,377 distinct coordinates.")

# --- Table 9: 3.23246 rounds to 3.232
rep("| recent factor, global | 2.416 | 3.233 |", "| recent factor, global | 2.416 | 3.232 |")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print(f"{len(edits)} edits applied")
for o, n in edits:
    print("  -", o.replace("\n", " "), "=>", n.replace("\n", " "))
