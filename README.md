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
2026-12-06 with Dataiter 2.3, Pandas 3.0.6, Polars 2.2.0, NumPy 2.5.4,
PyArrow 26.0.0 and Python 3.14.10 on an AMD Ryzen 7 8700G (8 cores, 16
threads) with 32 GB of RAM, using the [speed-comparison
skill](.agents/skills/speed-comparison/SKILL.md).

| Dataset                    | Rows  | Shape                    | Dataiter | Pandas | Polars |
| :------------------------- | ----: | :----------------------- | -------: | -----: | -----: |
| OurAirports                |  0.2M | 6 CSV files, joins       |      0.3 |    0.3 |    0.1 |
| Chicago crimes 2019–2024   |  1.4M | 6 CSV files, strings     |      1.8 |    4.3 |    0.6 |
| Binance 1-minute klines    |  3.9M | 2,700 small CSV files    |      4.1 |    7.2 |    1.3 |
| Stack Overflow 2023        |   13M | Parquet, binary strings  |      4.5 |    6.9 |    1.4 |
| PUDL EIA generators        |  6.3M | Parquet, 14/114 columns  |      5.3 |    4.4 |    0.8 |
| ACS PUMS California 2023   |  0.6M | CSV, 287 + 241 columns   |      5.9 |    8.4 |    4.5 |
| UK Land Registry 2019–2024 |  6.1M | 6 CSV files, strings     |      7.4 |   18.7 |    8.1 |
| OpenPowerlifting           |  4.1M | CSV, 42 columns          |      8.3 |   15.8 |    2.3 |
| NOAA Storm Events          |  2.1M | 154 gzipped CSV files    |      9.4 |   20.9 |    2.2 |
| BTS flights 2024 H1        |  3.5M | 6 CSV files, 110 columns |     10.2 |   19.6 |    3.1 |
| IMDb                       |   24M | Gzipped TSV, strings     |     11.0 |   25.9 |    1.9 |
| Binance BTC trades 2024-03 |   60M | CSV, 5 GB, numeric       |     14.5 |   24.8 |    2.8 |
| Ookla speedtest 2024 Q1    |   10M | Parquet, long strings    |     14.7 |    8.9 |    2.6 |
| **Total**                  |       |                          |   **98** |**166** | **32** |
| **Geomean vs. Dataiter**   |       |                          | **1.00** |**1.60**|**0.31**|

- Dataiter's lead over Pandas comes from reading CSV files: Dataiter
  uses PyArrow, which is much faster than Pandas' default engine, e.g.
  3.7 s vs. 18.7 s for the 5 GB trades file. Excluding reading, the two
  are about even, Pandas being around 10% faster (geomean).

- Pandas is faster with Parquet files that have a lot of string data,
  which Pandas keeps in Arrow format, while Dataiter converts it to
  NumPy. For the Ookla tiles, reading takes 2.3 s vs. 0.6 s and
  combining the fixed and mobile data with its long strings and adding
  columns 2.7 s vs. 0.3 s.

- Dataiter operations copy all columns, which makes them slow on wide
  data, e.g. joining route averages to the 68-column flights takes
  0.9 s vs. 0.2 s in Pandas.

- Datetime operations are slower than in Pandas, e.g. `dt.floor` and
  `dt.hour` of 60M timestamps take 0.6 s and 1.2 s vs. 0.1 s and 0.5 s.
  Together with the joins, this makes Dataiter slower than Pandas for
  the trades data after reading. (dt part fixed since in
  [24af377](https://github.com/otsaloma/dataiter/commit/24af377))

- Grouping by strings is now on par with or faster than Pandas, e.g.
  finding each lifter's best result takes 1.8 s vs. 2.7 s and
  repeat sales of houses (three string keys) 3.2 s vs. 4.1 s.

- Polars is around three times faster than Dataiter and five times
  faster than Pandas, largely thanks to multi-threading. Polars is not
  faster for the house sales, where its window function over three
  string keys takes 7.0 s, and the PUMS households, where its type
  inference fails unless it scans the whole file, making reading take
  3.5 s.

- Peak memory use of Dataiter is usually higher than of Pandas and
  Polars, e.g. 15 GB vs. 7 GB (Pandas) and 10 GB (Polars) for the
  trades data.
