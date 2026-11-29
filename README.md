# Simple, Light-Weight Data Frames for Python

[![PyPI](https://img.shields.io/pypi/v/dataiter.svg)](https://pypi.org/project/dataiter)
[![Downloads](https://pepy.tech/badge/dataiter/month)](https://pepy.tech/project/dataiter)

Dataiter's **`DataFrame`** is a class for tabular data similar to R's
`data.frame`, implementing all common operations to manipulate data. It
is under the hood a dictionary of NumPy arrays and thus capable of fast
vectorized operations. You can consider it to be a light-weight
alternative to Pandas with a simple and consistent API. Performance-wise
Dataiter relies on NumPy and PyArrow and is slightly faster than Pandas,
but significantly slower than Polars, see [Speed
Comparison](#speed-comparison) below.

## Installation

```bash
# Latest stable version
pip install -U dataiter

# Latest development version
pip install -U git+https://github.com/otsaloma/dataiter
```

## Quick Start

```python
>>> import dataiter as di
>>> data = di.read_csv("data/listings.csv")
>>> data.filter(hood="Manhattan", guests=2).sort(price=1).head()
.
        id      hood zipcode guests    sqft price
     int64    string  string  int64 float64 int64
  ──────── ───────── ─────── ────── ─────── ─────
0 42279170 Manhattan   10013      2     nan     0
1 42384530 Manhattan   10036      2     nan     0
2 18835820 Manhattan   10021      2     nan    10
3 20171179 Manhattan   10027      2     nan    10
4 14858544 Manhattan              2     nan    15
5 31397084 Manhattan   10002      2     nan    19
6 22289683 Manhattan   10031      2     nan    20
7  7760204 Manhattan   10040      2     nan    22
8 43292527 Manhattan   10033      2     nan    22
9 43268040 Manhattan   10033      2     nan    23
.
```

## Documentation

https://dataiter.readthedocs.io/

If you're familiar with either dplyr (R) or Pandas (Python), the
comparison table in the documentation will give you a quick overview of
the differences and similarities in common operations.

https://dataiter.readthedocs.io/en/stable/comparison.html

### For Coding Agents

Dataiter's API is small enough that the complete documentation fits in
about 50k tokens. Coding agents can read all of it in one go and know
the whole API before writing any code. This differs from bigger
packages, like Pandas and Polars, which must fight against outdated
training data and introduce their huge API piecemeal, hoping the agent
knows what to ask for. For best results, have your agent download
`llms-full.txt` and read it in full, rather than fetch it with a tool
that summarizes web pages. Each documentation page is also available as
Markdown by replacing `.html` with `.md` in the URL.

- https://dataiter.readthedocs.io/en/stable/llms-full.txt
- https://dataiter.readthedocs.io/en/stable/data-frame.md

## Development

Install uv from https://docs.astral.sh/uv/ and then run

    uv sync

## Speed Comparison

End-to-end analyses of real-world data, each a chain of 8–10 typical
steps (reading, cleaning, joining, aggregating, pivoting etc.), written
idiomatically in Dataiter, Pandas and Polars (eager API), producing the
same results. Total time in seconds, best of three runs. Done on
2026-11-28 with Dataiter 2.2, Pandas 3.0.6, Polars 2.2.0, NumPy 2.5.4,
PyArrow 26.0.0 and Python 3.14.10 on an AMD Ryzen 7 8700G (8 cores, 16
threads) with 32 GB of RAM, using the [speed-comparison
skill](.agents/skills/speed-comparison/SKILL.md).

| Dataset                    | Rows  | Shape                    | Dataiter | Pandas | Polars |
| :------------------------- | ----: | :----------------------- | -------: | -----: | -----: |
| CBP county business        |  1.1M | CSV, pivots              |      0.6 |    1.0 |    0.1 |
| IRS SOI ZIP code income    |  0.2M | CSV, 167 columns         |      1.3 |    2.8 |    0.3 |
| MovieLens 32M              |   32M | CSV, integer keys        |      6.3 |   16.6 |    1.5 |
| NYC yellow taxi 2024 Q1    |  9.2M | Parquet, 19 columns      |      9.9 |    8.0 |    1.6 |
| Divvy bike trips 2024      |  5.7M | 12 CSV files, strings    |     10.6 |   13.6 |    2.5 |
| TPC-H SF5                  |   30M | Parquet, joins           |     12.5 |   14.3 |    2.4 |
| GTFS Netherlands           |   24M | CSV, time strings        |     13.6 |   20.0 |    1.2 |
| GeoNames                   |   13M | TSV, strings             |     21.6 |   35.5 |    3.2 |
| NOAA GSOD 2023             |  4.0M | 12,311 small CSV files   |     21.7 |   17.1 |    2.2 |
| NYC Uber/Lyft 2024-01      |   20M | Parquet, 24 columns      |     23.2 |    9.7 |    3.0 |
| OpenCelliD cell towers     |   43M | CSV, 4.7 GB              |     27.8 |   46.5 |   11.0 |
| Wikipedia clickstream      |   44M | TSV, strings             |     79.1 |   72.6 |    7.3 |
| **Total**                  |       |                          |  **228** |**257** | **36** |
| **Geomean vs. Dataiter**   |       |                          | **1.00** |**1.23**|**0.17**|

- Dataiter's lead over Pandas comes from reading files: Dataiter reads
  CSV with PyArrow, which is much faster than Pandas' default engine,
  e.g. 5 s vs. 35 s for the cell towers. Excluding reading, Pandas is
  about 1.4 times faster than Dataiter. Pandas' `engine="pyarrow"` reads
  faster than Dataiter, but fails on some files.

- Dataiter operations copy all columns, which makes them slow on wide
  data, e.g. joining zone names to the 24-column Uber/Lyft data takes
  4.1 s vs. 1.3 s in Pandas.

- Grouping by strings is around three times slower than in Pandas, e.g.
  counting origin–destination zone pairs of Uber/Lyft trips takes 2.4 s
  vs. 0.8 s. This dominates the clickstream analysis.

- Reading many small files is slow in Dataiter and Pandas, which read
  each file separately, while Polars reads a glob in parallel. (fixed
  since in [152db58](https://github.com/otsaloma/dataiter/commit/152db58))

- Polars is six to seven times faster than Dataiter and Pandas, largely
  thanks to multi-threading.

- Peak memory use of Dataiter is usually somewhat higher than of Pandas
  and Polars, e.g. 19 GB vs. 11 GB (Pandas) and 16 GB (Polars) for the
  Uber/Lyft data.
