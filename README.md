# incomplete-crime-counts

Code and derived data for the paper

> **When reporting-delay correction harms a crime map: spatial support, absolute
> loss, and count reconstruction**

The paper asks whether dividing an incomplete crime count by its completion share
still helps once the map's spatial support changes. On 3.55 million New York City
records and a Los Angeles County extract, the same correction lowers mean absolute
error by 52% at the police-precinct scale and raises it by 89% at a 250 m cell.
A negative-binomial median of the unreported mass removes the failure at a cell
size of roughly one incident per unit-day.

This repository holds the analysis code and the derived tables of counts. It does
not hold the manuscript, which is under review.

## What is here

| Path | Contents |
|---|---|
| `experiments/thesis/` | the estimator implementations, the figure scripts, and the derived tables every number is computed from |
| `experiments/thesis/data/figures/` | the figure files at the resolution the journal requires |
| `experiments/second_city/` | the Los Angeles County second-agency check |
| `experiments/nowcast/` | the reporting-delay nowcasting experiment |

## Reproducing the numbers

Python 3.11 with `pandas`, `numpy`, `scipy`, `pyproj`, `matplotlib`. Create a
virtual environment, install those packages, then from `experiments/thesis/`:

```
python w_all.py            # Tables 2, 3, 4 and the quintile decomposition
python w7_scale.py         # the five-level support ladder
python w13_decision.py     # the decision layer
python w2_budget.py        # the reconstruction budget
python w12_boot.py         # block-bootstrap intervals
python w3_jitter.py        # coordinate perturbation
python w21_freshness.py    # the reporting-speed sweep of Section 6.4
python fig_delay.py        # and the other fig_*.py scripts, one per figure
```

Every script reads the archived tables in `data/` and writes either a table or a
figure; none of them downloads data. `experiments/second_city/l1_scale.py`
reproduces the second agency, and `experiments/nowcast/s3_nowcast.py` the
forecast experiment.

## Data

The incident extracts are derived from two public sources:

* NYPD Complaint Data Historic, NYC Open Data — <https://data.cityofnewyork.us/d/qgea-i56i>
* Part I and II crime service, Los Angeles County Sheriff's Department — Los Angeles
  County ArcGIS `Sheriff/Part1_and_Part2_Crimes` feature service

Derived tables of counts are redistributed here without free-text fields. The raw
extracts are not included: they are large, and they are available from the sources
above.

## Licence

Code: MIT (see `LICENSE`). Derived tables and figures: CC BY 4.0.
