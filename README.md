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

End-to-end analyses of real-world data, each a chain of 10 typical steps
(reading, cleaning, joining, aggregating, pivoting etc.), written
idiomatically in Dataiter, Pandas and Polars (eager API), producing the
same results. Total time in seconds, best of three runs. Done on
2026-12-23 with Dataiter 2.4, Pandas 3.0.6, Polars 2.2.0, NumPy 2.5.4,
PyArrow 26.0.0 and Python 3.14.11 on an AMD Ryzen 7 8700G (8 cores, 16
threads) with 32 GB of RAM, using the [speed-comparison
skill](.agents/skills/speed-comparison/SKILL.md).

| Dataset                    | Rows  | Shape                    | Dataiter | Pandas | Polars |
| :------------------------- | ----: | :----------------------- | -------: | -----: | -----: |
| UK road safety             |  2.1M | 3 CSV files, joins       |      1.7 |    5.9 |    0.5 |
| UCI household power        |  2.1M | CSV, time series         |      1.8 |    9.0 |    0.5 |
| JHU COVID-19 US            | <0.1M | 2 CSV, 1,154 columns     |      2.7 |    3.3 |    0.9 |
| College Scorecard          | <0.1M | CSV, 3,306 columns       |      3.2 |   12.5 |    1.7 |
| World Bank WDI             |  0.4M | CSV, 70 columns, pivots  |      4.9 |    5.0 |    1.3 |
| FEC contributions 2014     |  2.2M | CSV, strings             |      5.5 |    8.3 |    0.9 |
| Cricsheet ball-by-ball     |  3.2M | 7,690 small CSV files    |      5.9 |   24.5 |   17.4 |
| nflverse NFL 2014–2023     |  0.5M | Parquet, 372 columns     |      6.4 |    4.4 |    1.2 |
| Backblaze drives 2019-01   |  3.3M | 31 CSV, 129 columns      |      8.0 |   19.4 |    3.1 |
| Yambda music listens       |   46M | Parquet, integers        |      8.1 |   12.9 |    2.2 |
| Amazon review polarity     |  3.6M | Parquet, long texts      |     14.8 |   32.2 |    2.5 |
| Lichess puzzles            |  6.2M | CSV, strings, explode    |     20.9 |   32.5 |    4.2 |
| NOAA GHCN-Daily 2023       |   38M | CSV, 1.4 GB, strings     |     21.6 |   27.1 |    4.7 |
| **Total**                  |       |                          |  **105** |**197** | **41** |
| **Geomean vs. Dataiter**   |       |                          | **1.00** |**1.96**|**0.32**|

- Dataiter's lead over Pandas comes mostly from CSV files: Dataiter uses
  PyArrow, which is much faster than Pandas' default engine, e.g. 4.4 s
  vs. 15.0 s to read the GHCN data and 0.2 s vs. 5.1 s to write the
  power data. Excluding reading and writing CSV files, the two are about
  even, Dataiter being around 7% faster (geomean).

- Datasets differ mostly by how much of the time is spent on CSV files.
  Pandas is faster than Dataiter only for the NFL data, which is read
  from Parquet and wide: Dataiter operations copy all columns, e.g.
  joining team ratings to the 372-column plays takes 0.35 s vs. 0.01 s.

- Strings are what's slowest in Dataiter, e.g. counting 28M puzzle
  themes takes 1.3 s vs. 0.2 s if encoded as integers. Pandas keeps
  strings in Arrow format, which makes e.g. filtering the GHCN data
  faster, 0.7 s vs. 3.8 s, as well as reading the reviews from Parquet,
  0.6 s vs. 1.5 s.

- Dataiter is faster than Pandas in e.g. sorting by multiple keys,
  finding listening sessions (1.1 s vs. 3.3 s), exploding themes (2.8 s
  vs. 8.0 s), parsing datetimes (0.4 s vs. 2.4 s) and calculating the
  lengths and word counts of reviews (2.3 s vs. 16.8 s).

- Polars is around three times faster than Dataiter and six times faster
  than Pandas, largely thanks to multi-threading. The exception is the
  Cricsheet data, where Polars by default keeps the data read from small
  files in 15,000 chunks, making writing CSV take 14.9 s. Calling
  `rechunk` first avoids that, bringing the total to around 3 s.

- Peak memory use of Dataiter is usually higher than of Pandas and close
  to that of Polars, e.g. 8.4 GB vs. 5.4 GB (Pandas) and 8.5 GB (Polars)
  for the GHCN data.
