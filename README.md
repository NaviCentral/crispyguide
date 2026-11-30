# crispyguide

A personal quantitative analysis system for US equities and ETFs, for investing
and medium-term trading. It is analysis only: trades are placed by hand.

Phase 1, in this repo now, is the data foundation: nightly ingestion from
Sharadar, a local data lake, health checks, and a small web interface.

## How it fits together

| Machine | Role | Runs |
|---|---|---|
| Mac Studio, `haruhi.home.arpa` (server, always on) | Owns the data | Nightly ingestion, web UI, JupyterLab, lake file server |
| GPU PC, `friday.home.arpa` (worker, on demand) | Heavy model training | A mirrored copy of the lake |
| Any laptop or phone | Client | A browser, over the LAN or the VPN |

The lake is one Parquet file per Sharadar table plus `manifest.json`, queried
with DuckDB. Tables are reloaded whole whenever Sharadar republishes them,
because adjusted prices and fundamentals are restated in place.

```
data/
  lake/   stocks.parquet, funds.parquet, fundamentals.parquet, ..., manifest.json
  raw/    the vendor's bulk zips, kept so the lake can be rebuilt
```

## Try it without a subscription

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # Windows: .venv\Scripts\pip
cg sample                               # loads Sharadar's free AAPL and SPY sample
cg web                                  # http://localhost:8501
```

## Server setup (haruhi)

1. Install Docker Desktop or OrbStack.
2. Create `~/crispyguide/.env` from `.env.example`, and set `SHARADAR_API_KEY`, `JUPYTER_TOKEN`, and
   `CG_DATA_DIR` (a directory on the large disk).
3. From the development machine: `python scripts/deploy.py haruhi`
4. `docker compose run --rm web cg backfill` for the first load.

After that the scheduler reloads changed tables every day at 06:30 local time.

| Service | Address |
|---|---|
| Web UI | `http://haruhi.home.arpa:8501` |
| Lake file server for workers | `http://haruhi.home.arpa:8502` |
| JupyterLab | `http://haruhi.home.arpa:8888` |

Only Jupyter has a token. Keep these ports on the LAN. Access from outside goes through
the VPN on the router. Do not forward them on the router.

To run without Docker, install the package and run `cg schedule`, `cg web
--host 0.0.0.0` and `cg serve-lake --host 0.0.0.0` as background services.

## Worker setup (friday)

Deploy with `python scripts/deploy.py friday`, then on friday:

```
cd crispyguide
.venv\Scripts\cg mirror http://haruhi.home.arpa:8502          # copies only tables that changed
```

Windows and Linux both work. Set `CG_DATA_DIR` in `.env` to choose where the
copy lives.

## Commands

| Command | What it does |
|---|---|
| `cg status` | Show tables, row counts, and last sync |
| `cg update` | Reload tables Sharadar has republished, then validate |
| `cg backfill` | Reload everything; run this after changing `SHARADAR_YEARS` |
| `cg validate` | Run the data health checks |
| `cg schedule --at HH:MM` | Run `update` daily |
| `cg sample` | Load the free sample |
| `cg serve-lake` / `cg mirror URL` | Share the lake with workers |
| `cg web` | Start the web interface |

## Upgrading the history tier

Change the plan at Sharadar, set `SHARADAR_YEARS` to `10` or `full`, and run
`cg backfill`. Nothing else changes.

## Data notes

- In `fundamentals`, use the as-reported dimensions (`ARQ`, `ARY`, `ART`) for
  backtests. Their `date` column is the filing date, so filtering on it avoids
  lookahead. The `MR*` dimensions include later restatements.
- `closeadj` is adjusted for splits, dividends and spinoffs; `close` for splits only.
- `daily.marketcap` and `daily.ev` are in millions of USD.
- The Sharadar licence is for personal use.

## Development and deployment

Development happens on a separate client machine, not on the server or worker.
Use `cg sample` there for a small local lake, or `cg mirror
http://haruhi.home.arpa:8502` for the real data, and run `pytest` before
deploying.

Code is pushed to the machines over SSH; they never pull from GitHub:

```
python scripts/deploy.py friday
python scripts/deploy.py haruhi
```

This copies the committed `HEAD` to `~/crispyguide` on the target, then
installs it (friday) or rebuilds the compose stack (haruhi). It needs SSH key
access and git on the target, and uses the `friday` and `haruhi` host aliases
in `~/.ssh/config`. Each target keeps its own `.env`, which is never copied.
