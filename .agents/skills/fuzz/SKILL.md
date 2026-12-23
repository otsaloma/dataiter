---
name: fuzz
description: End-to-end fuzzing of dataiter — work independently 30–60
  minutes doing realistic data analysis on a new ~50M row dataset,
  record API surprises, broken functionality, complicated or slow
  operations into ISSUES.md, then work through them one by one. Use
  when asked to fuzz dataiter or repeat the end-to-end exercise.
---

Work independently for 30–60 minutes doing data manipulation, data
science and data engineering with dataiter, including joins, filtering
etc. Like fuzzing, but end-to-end: do realistic full tasks, such as
calculating dashboard-type figures from raw data, not isolated little
operations. Download some suitable data from the internet. Keep a record
of any API surprises, broken functionality, complicated operations, slow
operations and excessive peak memory use. Then write your findings as
numbered items into `ISSUES.md` and present them to me, and we'll see if
there's something in dataiter that we should fix.

Regarding API surprises, note that Pandas is a pile of shit and our goal
is not to clone Pandas. Compare broadly across data frame
implementations in Python and R: Pandas, Polars, Arrow, dplyr. Is there
a consensus on how certain operations are done? Missing a consensus,
favor dplyr most as reference, it's the best designed API among those.

Regarding slow operations, note that we don't want to optimize
performance for just the single use-case of your current data. Look for
a change that speeds up an operation for your current data, but then
test other kind of data as well to make sure your suggestion would not
introduce regressions elsewhere. For example, if you find a join slow
for wide data with multiple integer join keys, test your suggestion also
for long data, string keys, datetime keys, single keys etc.

Regarding peak memory use, note that 2–3x is normal as per our API
design of returning copies as well as some parallel operations and
possibly delayed Arrow memory release. Anything over 3x is a candidate
to check if it's really necessary or could be avoided.

Regarding correctness, don't trust results that merely look plausible.
Compute the final figures of each analysis also in DuckDB and compare.
Match dataiter's documented semantics explicitly, not via defaults: sort
by keys, handle missing values, pick the matching estimator (e.g.
`stddev_samp`, `quantile_cont`) and compare floats with a tolerance.
Explain every mismatch: a bug or semantics the documentation doesn't
make clear are findings, a documented difference you overlooked is not.

Only list findings for operations that real analysis uses, and only ones
for which you recommend a change. Don't add artificial steps to your
analysis just to reach more findings. For each of your findings, you
must present a justification of why you hit that: what were you trying
to accomplish and how did the issue hinder that. All findings must be
based on idiomatic use of Dataiter. Any misuse or following quirks of
another library do not justify findings.

Start by reading `doc/_build/html/llms-full.txt` in full and work based
on that, since that's what we recommend users point their coding agents
at. If it doesn't exist, build the documentation first with `uv run make
doc`. Do not read the dataiter source code before writing and running
your analysis code! Real users will work based on the API documentation
and we want to make sure that alone enables writing code that works
right. Once you find an actual problem, such as slow performance, then
read the source code to understand what happens and to help you draft a
suggestion to fix the problem.

If you want to place your working files under this repo, put them under
`tmp/fuzz/{dataset}`. `tmp` is gitignored and persistent across our
sessions until eventually wiped by `make clean`.

Previously you have used the following datasets. Try something different
this time. Find preferably something with ~50M rows. Focus primarily on
tabular data and the `DataFrame` class.

- AEMO NEM MMSDM dispatch unit SCADA, dispatch prices, DUDETAILSUMMARY, GENUNITS and DUALLOC
- Amazon Reviews 2023 ratings and metadata
- Anaconda package data conda hourly downloads
- ANP série histórica de preços de combustíveis
- Avazu click-through rate (Avazu_x4) train, valid and test
- AWS Public Blockchain Data, Ethereum, CoinGecko, Binance
- Backblaze hard drive stats
- BACI CEPII bilateral trade flows, two releases, country and product codes
- Base Adresse Nationale (BAN) addresses
- Binance spot aggregated trades and klines
- BLS QCEW employment and wages, titles
- Brazil Portal da Transparência federal spending execution
- Brazil Receita Federal CNPJ companies, establishments, partners, Simples and lookups
- Brazil TSE 2022 election votes by section, section details, voter profile, candidates and polling places
- BTS DB1B airline origin and destination survey
- Building Data Genome 2 meters, metadata and weather
- CDC NCHS natality birth data
- CFPB HMDA loan/application register and filers
- CFPB consumer complaints, Census state codes and state population estimates
- Chicago crimes
- Chicago Divvy bike share trips and GBFS station feeds
- Chicago Traffic Crashes (crashes, vehicles and people)
- ClickBench hits web analytics
- ClinicalTrials.gov studies
- CMS DE-SynPUF beneficiary summaries, carrier, inpatient, outpatient and prescription drug event claims, ICD-9-CM descriptions
- CMS Medicare Physician & Other Practitioners
- CMS Medicare Part D Prescribers by Provider and Drug
- CMS Open Payments general, research and ownership payments, covered recipient profile supplement
- Citi Bike GBFS station feeds
- Citi Bike trips
- College Scorecard
- Common Crawl columnar URL index
- Complete Journey retail purchases, products, households, campaigns
- Corporación Favorita sales, items, stores, transactions and holidays
- COYO-700M metadata
- crates.io database dump and version download archive
- Cricsheet ball-by-ball CSV and match JSON
- Criteo display advertising challenge (Criteo_x1) and Criteo attribution dataset
- DBpedia entities OpenAI embeddings
- Deutsche Bahn train stops
- Digitraffic rail train dumps, stations and delay cause codes
- Digitraffic TMS (LAM) raw vehicle data and stations
- DVF geolocated French real estate transactions
- DWD 10-minute air temperature observations, recent and historical, and station list
- ECB Euro foreign exchange reference rates
- EIA-930 electricity balance and balancing-authority interchange
- EPA AQS air quality and monitors
- EPA ECHO ICIS-NPDES DMRs, limits, permits, facilities and ATTAINS
- EPA TRI basic data files
- EU TED public procurement contract award notices, contract notices and Eurostat NUTS GeoJSON
- Eurostat regional population, GDP, area and demographic indicators
- Eurostat weekly deaths by NUTS region, population and GEO codelist
- FAOSTAT detailed trade matrix and crops and livestock production
- FDA FAERS adverse event reports
- FDA MAUDE device reports
- FDA NDC Directory products and packages, current and excluded
- FEC campaign finance contributions, committees and candidates
- FEMA NFIP claims and policies
- FMCSA inspections, violations, units, crashes and company census
- football-data.co.uk match results
- Foursquare Open Source Places (two snapshots)
- France departments GeoJSON
- GBIF species occurrences, datasets and country codes
- GDELT events
- GeoNames cities and countries
- German states GeoJSON
- GHCN-Daily weather, stations and inventory
- GH Archive GitHub events
- GitHub repositories metadata
- GLEIF LEI golden copy, relationship records and ISIN mapping
- Goodreads (UCSD Book Graph) fantasy interactions, books, authors, works and genres
- Google Books Ngram 1-grams and total counts
- Google Local (UCSD) reviews and business metadata
- GTEx gene expression by tissue, sample attributes and subject phenotypes
- Hacker News items
- Helsinki city bikes, HSL city bike stations
- Hugging Face Hub model and dataset cards with metadata
- HuggingFace FineWeb sample
- IANA root zone database
- IBGE municipalities, municipal mesh GeoJSON and SIDRA aggregates
- iCite metadata and references
- IMDb non-commercial datasets
- iNaturalist open data observations, taxa and observers
- Inside Airbnb listings, calendar and reviews
- INSEE fichier des personnes décédées, COG communes, departments, regions, countries and commune changes
- INSEE SIRENE business register, geo.api.gouv.fr communes, departments and regions
- Instacart Online Grocery orders, baskets, products, departments
- Iowa Liquor Sales, Census county population estimates and plotly US counties GeoJSON
- ISO 639-3 language codes
- ISO-3166 Countries with Regional Codes
- ITA web server logs (NASA, ClarkNet, Saskatchewan, Calgary)
- JHU CSSE COVID-19 time series and UID lookup table
- KuaiRand-Star short-video recommendation events, items, item statistics, item tags, users and video categories
- LAPD crime data and LAPD divisions GeoJSON
- Last.fm 1K users listening histories and user profiles
- Lichess puzzle database
- Lichess standard rated games and chess openings
- Loghub HDFS and BGL logs with anomaly labels
- London smart meter (LCL) half-hourly readings
- Low Carbon London smart meter readings and tariffs
- M5 Walmart sales, calendar and sell prices
- MarineCadastre/NOAA AIS vessel positions
- MBTA GTFS schedule
- MediaWiki history dumps
- Medicaid State Drug Utilization Data
- Meteostat daily weather
- Mexico SSA COVID-19 open data
- Microsoft US building footprints
- Million Song Dataset Taste Profile triplets, tracks, years and tagtraum genres
- mledoze/countries country names, regions and currencies
- MovieLens 25M
- MusicBrainz database dump
- MTA subway hourly ridership and subway stations
- MTA subway turnstile usage
- NASA Exoplanet Archive planetary systems and composite parameters
- NASA FIRMS active fire detections
- Natural Earth 110m countries GeoJSON
- NCBI ClinVar variant summaries
- NCBI Gene gene info, GO annotations, orthologs, PubMed links and taxonomy
- Netflix Prize ratings, titles, probe and qualifying sets
- nflverse NFL play-by-play, games, players, rosters and participation
- NHSBSA English Prescribing Data, BNF code information, dispensing practices
- NHTSA vehicle safety complaints, recalls and defect investigations
- NLM RxNav
- NOAA GSOD daily weather
- NOAA ISD global hourly observations
- NOAA NDBC buoy standard meteorological data and station table
- NOAA Storm Events details, fatalities and locations
- NPPES NPI registry and registry API
- NREL ResStock building timeseries, metadata, weather and PUMA GeoJSON
- NVD CVE JSON feeds
- NWS active weather alerts
- NY SPARCS hospital inpatient discharges
- NYC 311 service requests
- NYC Citywide Payroll
- NYC DOF parking violations, violation codes and camera violations
- NYC motor vehicle collisions
- NYC taxi
- NYISO real-time generator LBMP and generator list
- OMIE day-ahead electricity bidding curves and marginal prices
- Ookla open data fixed broadband performance tiles
- open-apply-jobs job postings
- OpenCelliD cell towers and mobile network operators
- OpenAlex works, institutions, sources and topics
- OpenAQ air quality measurements archive
- OpenFlights airlines
- Open-Meteo weather
- Open Food Facts products and Open Prices
- Open Library works, authors, ratings and reading log dumps and author works API
- Open Power System Data time series
- OpenMathInstruct-2
- OpenPowerlifting
- OpenSky Network flight lists and aircraft
- opentransportdata.swiss Ist-Daten and service points
- OSV vulnerabilities
- OurAirports airports and countries
- Overture Maps infrastructure
- Overture Maps places
- PlaneQuery ADS-B flights
- Polymarket historical data quotes, trades, markets, market outcomes, events and resolutions
- PUDL EPA CEMS emissions, EIA plants, generators, EPA–EIA crosswalk
- PyPI file downloads and package JSON API metadata
- RDW open data registered vehicles, fuels, APK inspections, found defects, defect codes, recalls, recall risks and statuses
- REES46 multi-category store e-commerce events
- RelBench Avito online classifieds
- RelBench Event Recommendation
- RelBench H&M fashion retail
- Retrosheet plays, game info, batting, pitching, fielding and biographical files
- RFSD Russian Financial Statements Database
- Rijden de Treinen train services, stations and disruptions
- RTE France éCO2mix national electricity generation and consumption
- SBA PPP loans, Census county population estimates and NAICS 2017 codes
- Seattle Public Library checkouts and data dictionary
- SEC EDGAR Financial Statement Data Sets
- SEC Form 13F data sets
- sensor.community (Luftdaten) sensor readings
- SF Fire Department calls for service and fire incidents
- SF street trees
- SSA baby names
- Stack Overflow data dump
- Stanford Open Policing traffic stops
- Statcast baseball pitches
- Statistics Canada labour force, wages, CPI and population tables and cube metadata
- StatsBomb open data
- Steam game recommendations, games, games metadata and users
- Taobao ad display/click (TaobaoAd_x1)
- Tatoeba sentences, links, tags, audio and user reviews
- TikTok-10M videos
- TPC-H
- Tranco top-1M domain ranking
- Tulu 3 SFT mixture
- UCI ElectricityLoadDiagrams20112014
- UCI Gas Sensor Array Temperature Modulation
- UCI Individual Household Electric Power Consumption
- UCI Online Retail II
- UCI PAMAP2 Physical Activity Monitoring
- UK Companies House basic company data and persons with significant control
- UK DfT road safety (STATS19) collisions, vehicles and casualties
- UK DVSA anonymised MOT tests, failure items and lookups
- UK Environment Agency flood monitoring readings archive, stations and measures
- UK Land Registry price paid
- UK police street crimes, outcomes and stop and search
- UN/LOCODE code list
- US Census ACS 5-year summary files
- US Census ACS PUMS
- US Census LEHD LODES commuting flows, jobs and crosswalk
- US Census national county codes
- US Census ZCTA gazetteer
- US states GeoJSON
- US flights
- USDA FoodData Central foods, branded foods, nutrients and portions
- USDA NASS Quick Stats crops, animals and products, economics
- USGS earthquake catalog and contributors
- USGS instantaneous values
- USGS North American Bird Banding Program (NABBP) and lookups
- USPTO PatentsView patents, applications, CPC, assignees and inventors
- Voteview congressional roll-call votes, members, roll calls and parties
- WikiNEuRal
- Wikipedia clickstream
- Wikipedia pageviews, Wikimedia sitematrix
- World Bank country population
- World Bank World Development Indicators, countries and series
- Yandex Yambda music events, likes and artist and album mappings
- Zillow Home Value Index by ZIP code
- YOOCHOOSE (RecSys Challenge 2015) clicks and buys

When done, add the datasets you used to the above list in this file
(`.agents/skills/fuzz/SKILL.md`).

## Working Through the Findings

Re-read `ISSUES.md` first, I might have edited it. Then go through the
items in order, one at a time: (1) Present the issue and your
suggestion, or options with a recommendation, and wait for my decision.
(2) Implement it, including tests and a `NEWS.md` entry if user-visible.
(3) Present the result with a proposed commit message and commit once I
approve. (4) Remove the item from `ISSUES.md`, but keep the numbering.
Add any new issues found along the way as new items instead of expanding
the current one. Finally, remove `ISSUES.md` once empty and commit this
file if not yet committed.
