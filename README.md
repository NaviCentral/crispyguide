# crispyguide

[![CI](https://github.com/NaviCentral/crispyguide/actions/workflows/ci.yml/badge.svg)](https://github.com/NaviCentral/crispyguide/actions/workflows/ci.yml)

A personal observatory for US equities and ETFs. It watches prices, company
filings and the economy for what is changing and what goes with what, tests any
pattern you describe against history, and keeps an honest record of which
findings held up afterwards. It is analysis only: trades are placed by hand.

It began as a search for stocks to pick, and that work is all still here: a
nightly data lake, strategies with a screener and a backtester
([Research](#research)), trained models ([Machine learning](#machine-learning)),
forward tracking ([Track record](#track-record)) and your own holdings from the
broker ([Portfolio](#portfolio)). What it found is why the aim changed in
December 2026. The models rank stocks better than chance, but the portfolios
built from them show no return beyond well-known tilts that can be told from
luck; six groups of new signals added nothing to the models; only the fund
rotation kept an edge ([How sure is a result?](#how-sure-is-a-result)). The
same data says a good deal about what is going on, even where it doesn't say
what to buy.

Where it is going, in order:

1. **A test bench and a findings record.** Built: see
   [Studying a condition](#studying-a-condition) and [Findings](#findings).
2. **What is changing.** Built: a market page of gauges against their own
   history, with market-wide totals of insider trades, short interest, share
   issuance and warnings, and whatever is furthest from normal
   ([What is changing](#what-is-changing)).
3. **What companies are saying.** Built: how many companies' annual reports
   use a phrase, year by year, and which newly written risks are spreading;
   from the quarterly reports, both again quarter by quarter
   ([What companies are saying](#what-companies-are-saying)).
4. **How things are connected.** Built: stocks that move together, what each
   responds to among rates, credit, oil, gold and the dollar, and companies
   whose reports read alike or name each other
   ([How things are connected](#how-things-are-connected)).
5. **Letting the machine look.** Built: a scan for one thing moving before
   another, found on one half of history and confirmed on the other, with the
   number that pass by luck measured beside it
   ([Letting the machine look](#letting-the-machine-look)).

Those look across the market. Next is the other half of an analyst's day: one
company at a time, and the names you hold or watch. In order:

6. **One company, all of it.** Built: who it is, how the stock has done, ten
   years of results, its valuation against its own history, what the signals
   say of it, what its reports newly say, and whom it is connected to, on one
   page ([One company](#one-company)).
7. **Peers by what a company is.** Built: its comparison table drawn from the
   companies whose reports read like its own and the stocks that move like it,
   with its customers, suppliers and the companies its reports name beside
   them, not from a sector code ([One company](#one-company)).
8. **What the price assumes.** Built: the growth and margins today's price
   needs, set against what the company has done before and how often companies
   its size have done as much ([One company](#one-company)).
9. **This year's report against last year's.** Each report with its new
   passages marked and its dropped ones struck through.
10. **Segments and countries.** Revenue by line of business and by region, from
    the structured figures the SEC publishes with every report.
11. **A morning feed for the names you watch.** For holdings and watchlists:
    new filings and what they add, insiders buying together, short interest
    jumping, moves unusual for the stock, and trouble at a customer, supplier
    or peer.
12. **A calendar.** Results dates for those names, with each one's past
    reactions to its results, beside the economic releases and Fed meetings.
13. **Who owns it.** Funds' and activists' stakes from their SEC filings, and
    what the ETFs you rotate among actually hold.
14. **Scenarios for the portfolio.** The holdings under a move in rates,
    credit, oil, gold or the dollar, from what each stock responds to, and
    replayed through 2008, 2020 and 2022.
15. **A thesis for each position.** Why it is held and what would prove it
    wrong, checked against each new quarter and report, and scored like the
    findings.

Analyst estimates, earnings call transcripts and options prices would add more,
but need paid data; they wait until the rest shows what would be used.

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

The services run natively under `launchd` as the `quant` account, start at boot
with nobody logged in, and restart if they crash.

1. Install Python 3.13 with Homebrew (from an admin account).
2. From the development machine: `python scripts/deploy.py haruhi`. This creates
   `~/crispyguide` and its `.venv`.
3. As `quant`, create `~/crispyguide/.env` from `.env.example` and set
   `SHARADAR_API_KEY` and `JUPYTER_TOKEN`.
4. From an admin account, once:
   `sudo bash /Users/quant/crispyguide/deploy/macos/install-services.sh quant`
5. As `quant`, the first load: `cd ~/crispyguide && .venv/bin/cg backfill`

After that the scheduler runs every day at 06:30 local time: it reloads changed
tables, syncs broker accounts, records each tracked strategy's picks once a month
has closed, then asks any favourite questions scheduled for that day. Each deploy restarts the services. Logs are in `~/crispyguide/logs/`.

| Service | Address |
|---|---|
| Web UI | `http://haruhi.home.arpa:8501` |
| Lake file server for workers | `http://haruhi.home.arpa:8502` |
| JupyterLab | `http://haruhi.home.arpa:8888` |

Only Jupyter has a token. Keep these ports on the LAN. Access from outside goes
through the VPN on the router. Do not forward them on the router.

Re-run the install script only when the service definitions change. For a
Linux server, `compose.yaml` runs the same services in Docker instead.

## Worker setup (friday)

The code runs in WSL2 (Ubuntu 24.04), not on Windows itself: Smart App Control
blocks Python's unsigned compiled modules on the Windows side. WSL2 needs CPU
virtualisation (Intel VT-x) enabled in the BIOS.

One-time setup, from an administrator PowerShell on friday:

```
wsl --install -d Ubuntu-24.04 --no-launch
wsl -d Ubuntu-24.04 -u root -- bash -c "useradd -m -s /bin/bash -G sudo stebe; printf '[user]\ndefault=stebe\n' >> /etc/wsl.conf; apt-get update && apt-get install -y python3-venv git"
wsl --terminate Ubuntu-24.04
```

The `stebe` account inside WSL has no password. For admin work, start a root
shell with `wsl -u root` instead of using `sudo`.

If `(Get-CimInstance Win32_Processor).VirtualizationFirmwareEnabled` says
`False` after enabling VT-x, check `(Get-CimInstance Win32_ComputerSystem).HypervisorPresent`:
once the Windows hypervisor is running it hides the VT-x flag, so `True` there
means virtualisation is on.

Then deploy with `python scripts/deploy.py friday`, and on friday:

```
wsl
cd ~/crispyguide
.venv/bin/cg mirror http://haruhi.home.arpa:8502    # copies only tables that changed
```

Keep the lake inside the Linux filesystem (the default, `~/crispyguide/data`);
reading it through `/mnt/c` is much slower.

## NAS storage

Bulk data too big for the machines' own disks (text corpora, vendor archives)
goes on the NAS share `//navi.home.arpa/quant`, mounted at `~/nas` on the server
and on each worker. The lake and the small databases stay on local disk, where
they are fast and Time Machine backs them up.

Set it up once per machine, yourself, so the NAS password is typed at a hidden
prompt and nothing else ever sees it:

```
ssh -t haruhi 'bash crispyguide/deploy/macos/setup-nas.sh'
ssh -t friday "wsl -d Ubuntu-24.04 -u root -e bash /home/stebe/crispyguide/deploy/wsl/setup-nas.sh"
```

- **haruhi**: needs no admin rights. The share's address, with the password, is
  saved in `~/.crispyguide-nas`, readable by `quant` only. Cron remounts it at
  boot and checks it every five minutes (`logs/nas.log`). After a wrong password
  it stops retrying until setup is run again, so a changed password can't lock
  the NAS account.
- **friday**: runs as root inside WSL, installs `cifs-utils` if it's missing,
  saves the credentials in `/etc/crispyguide-nas.cred` (root only), and adds the
  share to `/etc/fstab`, so it is mounted whenever WSL starts.

**haruhi's background services need one more step.** macOS privacy protection
stops a background program reading a network volume unless it has Full Disk
Access, and it can't ask in the background, so the services report the share
as "mounted, but this process can't read it (Operation not permitted)". Logins
over SSH, and jobs started from them, are not affected. The program macOS holds
responsible is Homebrew's Python *launcher*, not `Python.app`:

```
.venv/bin/python -c "import os, sys; print(os.path.realpath(sys.executable))"
```

On haruhi, open System Settings > Privacy & Security > Full Disk Access. The +
dialog won't let that file be chosen, so open its folder in Finder (Go > Go to
Folder) and drag the file `python3.13` onto the list, switch it on, then restart
the services (a deploy does). The grant is tied to that exact build, so it must
be redone after Homebrew upgrades Python. If a different program is ever the one
refused, `deploy/macos/privacy-check.sh` reads macOS's privacy log as an admin
and shows which.

Run either setup again to change the password, or with `--remove` to undo it.
`cg status`, the scheduler's log and the Data health tab each say whether that
process can use the share. Code asks for it with `settings.nas()`, which is
`None` unless the share is really mounted, so nothing is ever written into an
empty folder by mistake. `CG_NAS_DIR` moves the mount point.

## Observatory

### What is changing

The **Market** tab (and `cg market`) is the first page: about fifty gauges, each
one reading a month of something about the stocks the models rank or about the
economy.

| Group | Gauges |
|---|---|
| Prices | The share of stocks that rose last month, are up over the year, are near a 52-week high or far below it; how differently stocks moved, and how alike (the average correlation between pairs); the typical stock's volatility |
| What has been paying | The best fifth of stocks less the worst over the past 3 and 12 months: on momentum, cheapness, profitability, size and calmness, and on the model's own ranking |
| Valuation | The typical earnings yield, the gap between cheap and dear, the share of loss-making companies |
| Results | Revenue growth, the share with earnings up on a year ago, debt to assets |
| Insiders | Companies with insider buying, and with selling; buyers among the insiders trading |
| Short interest | The typical stock's, the total by value, the share heavily shorted |
| Share issuance | Net issuance by value, companies issuing, companies buying back |
| Warnings | Companies with a warning in force, with two or more, and with each kind; how much of the typical report's risk text is new |
| Economy and rates | The S&P 500 against its trend and over the year, VIX, the 10-year yield and the curve, the federal funds rate, inflation and what is expected, credit spreads, unemployment and new claims, industrial production |

Most are also worked out for each sector. They come from the study panel
(below) and the lake, as known at each month end and at the latest close, and
are rebuilt each morning.

A reading means little alone, so each is set against its own history: the share
of its earlier months that today's is higher than. The page opens with the ones
**furthest from normal**, in the top or bottom twentieth of at least five years
of their own history, for the market and then sector by sector. At the close on
1 December 2026 those were:

- new unemployment claims, at 189,000: lower than in 99% of 336 earlier months;
- the credit spread, at 1.56 points: lower than in 96%;
- profitable companies, 14.8% ahead of unprofitable ones over three months:
  higher than in 98%;
- short interest in the typical stock, at 5.7% of its shares: the top twentieth
  of the 107 months FINRA's files cover, from 4.7% a year before.

And among the sectors: 46% of energy companies had a warning in force, the most
in 256 months and up from 32% a year before, most of it private sales of shares;
insiders were buying at 18% of healthcare companies, the fewest in 221 months,
down from 29%; and utilities' debt stood at a record 44% of their assets.

Pick any gauge for its history and **what followed readings like today's**: the
earlier months when it was at or beyond today's level, and what the average
stock returned over the next 3 and 12 months (for a sector's gauge, that
sector's stocks less the market). Such months come in runs, so they are counted
as separate spells, and the run leading up to today is today's spell, not an
earlier one:

```
$ cg market show credit_spread
Credit spread: 1.56 at 2026-12-01. Baa corporate bond yield over the 10-year Treasury: wide when
lenders fear defaults. That is higher than in 4% of the 336 earlier months since 1998-12 (their
middle: 2.27; range 1.43 to 6.06). Three months ago it was 1.54, a year ago 1.78.

It has been this low or lower for 5 of the latest months. Before that it was in 11 months, in 2
separate spells (beginning 2007-01, 2024-02).

Over the next year the average stock returned +6.8% on average, against +11.4% in all months; by
spell, from -2.4% to +7.7%.

2 spells is too few to expect the same again: read it as what happened, not what will.
```

That last line is the point. The page is a record of what happened, not a
forecast: two spells are two examples however many months they lasted. A gauge
that looks as if it leads something is a candidate for stage 5, where it would
have to hold in both halves of its history.

```
cg market                                   # every gauge, and what is furthest from normal
cg market show warned --sector Energy       # one gauge: its history, and what followed
cg market list                              # the gauges and what they mean
```

### What companies are saying

The **Reports** tab (and `cg filings phrase`, `themes`, `theme`) reads the annual
reports themselves: the risk factors and management's discussion of 80,518
reports from 7,783 companies, 2006 to now. They are kept in an index on the
server, so a search takes a few seconds and needs no NAS.

**A phrase over the years.** How many companies' reports use a word or a
phrase, each filing year, by sector, who used it first, and who added or
dropped it in their latest report. Whole words, in order; `tariff*` also finds
tariffs. Of the companies filing each year (3,539 so far in 2026):

| Phrase | 2016 | 2023 | 2025 | 2026 | |
|---|---|---|---|---|---|
| tariff* | 33.4% | 58.2% | 79.8% | 89.1% | Real estate companies: 13% in 2023, 88% now |
| artificial intelligence | 0.2% | 11.7% | 56.8% | 70.0% | Energy companies: 2% in 2023, 72% now |
| supply chain | 30.1% | 78.0% | 77.2% | 78.7% | Doubled from 2019 to 2022, and stayed |
| going concern | 17.2% | 19.2% | 16.9% | 17.2% | The peak was 19.4% in 2015; 29% of healthcare |
| glp-1 | 0.1% | 0.3% | 1.8% | 2.2% | Consumer defensive companies: none in 2023, 8.6% now |

Under the counts the page shows **the same idea in other words**: the newly
written risk passages closest in meaning to the ones using the phrase, whether
they use it or not.

**Risks that are spreading.** A risk passage is newly said when nothing in the
same company's report of the year before comes close to it in meaning (the
comparison described under [Company filings](#company-filings)). There are
1,278,522 such passages. They are sorted by meaning into 300 themes, each titled
by Claude from its most typical passages, and a theme's share is the companies
adding to it in a year, of those whose report could be compared. "Usual" is the
average of the five years before. Each month the sorting starts from the last
month's themes, so a theme keeps its number and its title, and moves only as far
as the new reports pull it.

| Spreading most in 2026 | Share | Usual | |
|---|---|---|---|
| Business use of AI technologies | 26.6% | 7.7% | 1.8% in 2023, 16.8% in 2024 |
| Company use of AI | 21.2% | 5.1% | 1.4% in 2023, 10.8% in 2024 |
| Tariffs and trade policy changes | 21.3% | 6.5% | 22.4% in 2025; the peak before that was 13.2% in 2019 |
| US tax law changes | 9.7% | 5.6% | 3.4% in 2025 |
| FDA disruptions and government shutdowns | 5.5% | 3.3% | 5.9% in 2025 |
| Dependence on third-party cloud providers | 3.8% | 2.0% | 1.8% in 2025 |
| Uncertain cryptocurrency regulation | 2.9% | 0.9% | 1.2% in 2025 |

| Fading most | Share | Usual | Peak |
|---|---|---|---|
| COVID-19 (three themes) | 0.3% to 0.7% | 11.7% to 20.5% | 2021 |
| ESG scrutiny and stakeholder expectations | 2.4% | 9.7% | 2023 |
| Russia-Ukraine war and sanctions | 2.3% | 7.8% | 2023 |
| LIBOR phase-out and replacement rates | 0.1% | 5.6% | 2020 |
| ESG and climate disclosure scrutiny | 5.2% | 9.5% | 2022 |
| Rising inflation and costs | 2.6% | 6.8% | 2023 |
| Physical effects of climate change | 2.3% | 5.3% | 2022 |
| Cyberattacks and security breaches | 11.4% | 14.3% | 2024 |

For one theme the page gives its years, the passages most typical of it, who
raised it first and which sectors are adding to it now.

What to keep in mind:

- **The computer sorts, Claude titles.** The sorting is by meaning alone, and
  Claude (Opus 5.5) titles each theme from its distinctive words and a dozen of
  its most typical passages, with a sentence saying what they are about. All
  300 cost $3.40 the first time; a theme that hasn't moved keeps its title. The
  sorting splits where a person wouldn't: two themes are artificial
  intelligence, two cryptocurrency, three covid, and several tax. A title is a
  reading of the passages, so read them before trusting it (`cg filings theme
  N`, or the Reports tab).
- **Some reports have gaps.** The sections can't be found in every report: of
  the 3,673 filed in 2026, 223 have next to no risk factors (under 2,000
  characters found), 194 next to no discussion, and 126 neither. A phrase's
  share is of the companies whose report has the section.
- **Not every report is held.** Of the 83,184 annual filings since 2006 that
  the fundamentals know of, 77,786 (93.5%) are. Another 814 are forms that
  aren't read (20-F and 40-F from foreign companies, 10-KSB from small ones).
  About 3,100 are figures taken from a prospectus before the company's first
  annual report, so there is nothing to fetch, and about 1,500 have no
  explanation yet. 1,155 of the reports held were filed under a company's
  earlier SEC number and found as described under
  [Company filings](#company-filings): 131 companies, among them ExxonMobil's
  21 years, Alphabet's as Google, Disney, BlackRock, DuPont's as Dow Chemical
  and Broadcom's as Avago.

```
cg filings phrase "tariff*"          # by year and sector, first users, added and dropped
cg filings phrase "going concern" --section risk
cg filings themes                    # the themes spreading most; --fading for the reverse
cg filings theme 98                  # one theme: years, typical passages, first movers
cg filings themes --name             # have Claude title the themes not titled before
```

**Quarter by quarter.** An annual report speaks once a year, and most arrive by
March. The quarterly reports (10-Q) fill in the year between: 242,722 of them
from 7,907 companies, 2006 to now. The Reports tab has a switch for each of the
two things read from them, and a theme's page charts it quarter by quarter.

*A phrase through management's discussion.* Each company is counted once a
quarter, by its quarterly report or, in the quarter it is filed, its annual
report. Of the companies reporting each quarter (3,395 so far in 2026Q4):

| Phrase | Before | When it moved | 2026Q4 |
|---|---|---|---|
| covid-19 | 0.0% in 2019Q4 | 8.5% in 2020Q1, 95.1% in 2020Q2 | 4.6% |
| tariff* | 12.3% in 2024Q4 | 24.3% in 2025Q1, 57.5% in 2025Q2 | 52.7% |
| government shutdown | 1.0% in 2025Q3 | 10.1% in 2025Q4, back to 3.6% in 2026Q1 | 3.0% |
| artificial intelligence | 2.7% in 2019Q4 | 6.1% in 2023Q4, 10.4% in 2024Q4, 19.3% in 2026Q2 | 21.7% |

*Risks added mid-year.* Most quarterly reports say in a line that their risk
factors haven't changed materially. Of the 222,521 that could be set against an
annual report of the company's, 74,440 (33%) write them out, and 49,957 (22%)
add at least one passage that is in neither the latest annual report nor the
quarterly reports since: 370,901 passages in all. In a usual year about one
quarterly report in five adds something; in 2008 it was 30%, and in 2020, 48%.
Each added passage goes to the nearest of the annual reports' 300 themes, and a
theme's share is the companies adding to it in a quarter, of those whose report
could be compared. "Usual" is the same quarter of the three years before, since
the quarters aren't alike: about 500 quarterly reports can be compared in a
first quarter, when the annual reports are filed, against 3,300 in the others,
so a first quarter's shares rest on few companies.

| Spreading most in 2026Q4 | Share | Usual |
|---|---|---|
| Milestone, royalty and financing payment obligations | 1.6% | 0.4% |
| Pending deals failing to close | 2.4% | 1.3% |
| Credit agreement covenants and default | 1.5% | 0.6% |
| Acquisition integration and hidden liabilities | 1.3% | 0.4% |
| Shareholder dilution from new stock issuance | 1.5% | 0.8% |
| Funding needs and going concern doubts | 1.1% | 0.5% |
| Access to additional capital | 1.3% | 0.7% |
| Company use of AI | 1.1% | 0.5% |

What the quarters add is timing. 13.5% of companies added a tariff risk
(theme 83) in a quarterly report filed in 2025Q2, against 0.1% in 2024Q4: most
of a year before their next annual report could say so. By 2026 it was in the
annual reports, and about 1% a quarter add it.

What to keep in mind:

- **A quarter is when the reports were filed.** 2026Q4 holds mostly reports on
  the quarter to September, and it isn't over.
- **The phrase is searched in the discussion only.** Most quarterly reports
  leave their risk factors out, so they aren't searched, and the shares are
  below the annual ones, which search both sections.
- **A spike a year ago looks like fading now.** The two themes about government
  shutdowns are among those fading most in 2026Q4, because 2025Q4 had a
  shutdown in it.
- **The shares are small.** 1% of a quarter's companies is about 30 of them, so
  only themes that at least 10 companies added to are ranked, and the passages
  are worth reading. The ranking takes in some boilerplate: "Introductory risk
  factor disclaimers" is third, because a company writing its risk factors out
  writes their preamble too.
- **Not every quarterly report can be compared.** 20,201 (8%) have no annual
  report of the company's held from the 400 days before them (a company's first
  quarters after listing, for one), and are left out of the shares.

```
cg filings phrase --quarterly "tariff*"   # quarter by quarter, through the discussion
cg filings themes --quarterly             # what the latest quarter's reports added; --fading
cg filings theme 83                       # one theme, with its last twelve quarters
```

### How things are connected

The **Connections** tab (and `cg links`) asks two things of the stocks ranked at
the latest close, from their prices alone.

**What moves together.** Each stock's daily returns over the past year have the
market's part taken out, and what is left is compared with every sector's
average and with every other stock:

- the sector a stock *trades like*, which is not always its own, and the one it
  traded like a year before;
- its closest company: the stocks whose moves were most like its own;
- groups that move as one, sorted by behaviour alone and then described by what
  is in them. A stock too loosely tied to any group is in none.

At the close on 1 December 2026, 202 of 1,769 stocks traded more like another
sector than their own. Verizon, AT&T and T-Mobile traded like consumer staples
(AT&T and T-Mobile had traded like utilities a year earlier), as did McDonald's
and Waste Management. The tightest groups were the regulated utilities (45
stocks), the oil producers (61), and the railways and truckers (26); a group of
103, two thirds of them technology companies and mostly semiconductors, also
held Caterpillar and GE Vernova. Exxon's closest company was Chevron (a
correlation of 0.85 once the market is taken out).

**What responds to what.** Each stock's and each sector's weekly returns over
three years are set against six things at once: the market, the 10-year
Treasury yield, the Baa credit spread, oil, gold and the dollar. The answer is
the move that went with a typical week's rise in each, the others held still:

| Sector | The market | Rates | Oil | Gold |
|---|---|---|---|---|
| Basic Materials | +1.8% | | | +0.9% |
| Communication Services | +1.7% | | | |
| Consumer Cyclical | +2.0% | -0.5% | | |
| Consumer Defensive | +0.9% | -0.3% | | |
| Energy | +1.4% | | +1.8% | |
| Healthcare | +2.1% | -0.6% | | |
| Industrials | +2.2% | | | |
| Technology | +3.1% | | | |
| Utilities | +0.8% | -0.5% | | +0.3% |

A blank is a link that can't be told from chance; credit spreads and the dollar
were blank for every sector. Stock by stock it is sharper: a typical week's
rise in oil went with +3.5% for Chord Energy (t 11.6) and -2.6% to -3.5% for
the airlines, and a typical week's rise in the 10-year yield with -2.2% to
-2.6% for the homebuilders (t about -4). These describe the past three years,
and they change.

**In their own words** uses each company's latest annual report instead of
its price: 4,072 companies (`cg filings kinship`, and the tab's third page).

- **Who reads alike.** Each report is reduced to the words that set it apart,
  and two companies are alike as far as those overlap. A company's ten closest
  are usually its industry: Nvidia's include AMD, Super Micro, Ambarella and
  Monolithic Power; Waste Management's start with Waste Connections, Republic
  Services and Casella. For 316 companies most of the ten are in another
  sector: Cass Information Systems, classed with industrials, reads like a
  financial company; Krispy Kreme, classed as consumer defensive, like the
  consumer cyclical companies; Mammoth Energy Services, an industrial, like
  the energy companies.
- **Who names whom.** Another company's name in a report is a lender, a
  customer, a supplier, a rival or a partner. The names are read from the
  reports as written, because capital letters are what tell Waste Management
  from waste management: from the risk factors, the discussion and the
  description of the business, where most customers and competitors are
  named. A name counts where it is written as one and is not part of a longer
  name ("Vertex Pharmaceuticals" is not Vertex Inc). A name made of ordinary
  words counts only with its legal ending ("Root, Inc.").

Of 17,713 links, 12,250 are sure: the name has several words, or the report
writes it out somewhere. The other 5,463 rest on one word alone and are shown
apart, because nothing in the wording tells them from something else. Chevron
is named for sure in 14 reports; 187 more use the word, and in most of those it
is the Chevron doctrine, which the Supreme Court overruled in 2024.

Named for sure in the most reports: the banks, Bank of America (278),
JPMorgan Chase (245) and Goldman Sachs (139), and the drug makers (Bristol Myers
Squibb 193, Eli Lilly 190, Johnson & Johnson 180, Merck 144, Pfizer 132).
Myriad Genetics (73) is high on the list because a Supreme Court case carries
its name. Before the description of the business was read there were 7,960
links; it more than doubled them.

**Who sells to whom** (`cg filings customers`, and the tab's fourth page). A
company must say which customers bring in 10% or more of its revenue, and many
name them: "Sales to Walmart Inc. accounted for 26% of net sales." Every annual
report since 2006 is read for those sentences, wherever in the report they are,
and the companies the models could rank are found in them, with the share of
revenue the sentence gives each:

- A customer is looked for under every name it has filed under (Wal-Mart
  Stores until 2018, then Walmart), the short names the report gives it
  ('General Motors Company ("GM")', then "GM"), the first word of a name it
  writes out in full (Ford Motor Company, then Ford), and its first word alone
  where no other listed company's name starts with it (Costco). A name two
  companies have used goes to the one listed when the report was filed: Dell
  is Dell Inc. in 2010 and Dell Technologies in 2020.
- A name that companies also write as an ordinary word (Target, Regions, Under
  Armour's "Under") counts only where the report writes it out with its legal
  ending somewhere ("Target Corporation") or lists it beside another customer.
  How ordinary a word is comes from the reports themselves: how often the
  latest descriptions of the business write it in small letters.
- A share goes to the company the sentence gives it to: "Ford accounted for 12%";
  "Amazon.com, Inc. and Wal-Mart, Inc. accounted for 11% and 9%,
  respectively"; the latest year's of "17%, 15% and 13% in 2025, 2024 and
  2023". Where several customers have one share between them ("Walmart, Target
  and Amazon, in the aggregate, accounted for 42%"), or the share is of a
  group ("our five largest customers accounted for 80%"), none is given. A
  threshold ("10% or more") and a change ("an increase of 8%") are not shares.
- Not counted: a company bought ("the acquisition of Xilinx"), one whose products
  are what is sold ("sales of Microsoft products", for a reseller), one paid
  ("we pay Marriott a management fee"), a source ("according to IMS Health"),
  and private, foreign and government customers, which have no stock to rank.

Of 80,518 reports, 11,913 from 2,342 companies name such a customer: 18,159
links, 11,044 with a share. Read through, a random 45 of them were about four in
five right. The wrong ones are mostly a name that is also a place or a word
(the Huron shale play, the city of Tyler) or a link that is not a sale (Costco
members buying a partner's insurance), and each link shows the sentence it came
from. The companies' own supply chains are not here: reports name suppliers
rarely and loosely, so the sentences that may are kept but not used.

Named as a large customer in the most companies' latest reports: Walmart (62,
typically 18% of the company's revenue), Amazon (42, 15%), the three drug
wholesalers Cencora (18), Cardinal Health (16) and McKesson (16), Lowe's (14),
GM and Home Depot (13 each), Exxon and Boeing (12 each), and Apple (11, typically
50%). Walmart's typical share of a supplier's revenue has stayed between 15% and
18% since 2006; Smucker's rose from 18% in 2006 to 34% in 2026. Apple's suppliers
grew more dependent on it: Cirrus Logic from 80% of its revenue in 2014 to 91%,
Skyworks from 47% in 2018 to 69% in 2024 (61% in 2026), Qorvo from 34% in 2017 to
50%. The most dependent are mostly drug developers living on one partner's
collaboration payments, and companies spun out of or built around one customer
(Hess Midstream, 97% from Chevron; Symbotic, 87% from Walmart).

**Does a supplier's stock follow its customers'?** Research on the 1980s and
1990s found that it did, a month later, because investors were slow to see the
link. On the test bench, the stocks whose named customers rose most in a month
(the top fifth, against the others with named customers) did 2.0% a year better
the next month (t 1.1, 249 months from 2006): +2.8% in the first half, +1.3% in
the second. Chance gives a t that large three times in ten. Mid-sized companies
showed +8% (t 3.1), but that is one of three size groups looked at after the
fact. The stocks whose customers fell most did no worse than the rest (-0.3%,
t -0.2), and a third or more of revenue from named customers went with 1.5% a
year less (t -1.4). Neither is a finding. The two measures stay on the Study tab
(`cus_return_1m`, `cus_share`) and are on trial as model inputs.

**On the Portfolio tab**, the same arithmetic says how many separate bets an
account's holdings amount to: how many unrelated holdings of equal risk would
be as diversified, the market's part aside. Twenty stocks that move together
are one bet; twenty unrelated ones are twenty. It also names the holdings that
move together.

```
cg links                       # unlike their sector, changed, groups, sector responses
cg links show XOM              # one stock: what it trades like, moves with, responds to
cg links driver oil            # the stocks that rise and fall most with oil
cg filings kinship             # reading like another sector; named in the most reports
cg filings kinship NVDA        # one company: who reads like it, whom it names, who names it
cg filings customers           # the most named customers, and the most dependent suppliers
cg filings customers SWKS      # one company: its customers' shares over the years, the sentences
```

### Letting the machine look

The pages above answer questions someone thought to ask. `cg scan --run` (and
the Study tab's fourth page) asks the rest, two ways:

- **One thing before another.** Every gauge, as a reading and as a change over
  three months, for the market and for each sector, against what came next: the
  average stock's return over 3 and 12 months, a sector's against the average,
  and what each style then paid.
- **Where an input pays.** The return gap between the best and worst fifth of
  stocks on each model input, among stocks low on a second measure and among
  those high on it.

A relation passes only if it shows in the first half of its months (a
t-statistic of 2.5) and again, with the same sign, in the second (2.0).
Thousands of pairs are tried, so some pass by luck, and how many is measured,
not assumed: the same search is run on scrambled data, each outcome shifted by
years against the gauges, which breaks any real link and leaves every series
as smooth as it was. For "where", the split is dealt out afresh among each
month's stocks.

Run on 2 December 2026:

| Search | Pairs tried | Passed | On scrambled data, average | At most |
|---|---|---|---|---|
| One thing before another | 2,490 | 73 | 18.6 | 25 |
| Where an input pays | 117 | 0 | 0.0 | 0 |

So there is something there: about four times what chance finds on average,
and three times the most it found. About 19 of the 73 are still expected to be
luck, and nothing says which. The scrambled count is
as high as it is because readings that drift for years and returns that overlap
make ordinary t-statistics too generous, even with the usual corrections; that
is why it is the yardstick. The strongest that passed:

| A high reading of | Was followed by | t, first half | t, second half | After high readings | After low |
|---|---|---|---|---|---|
| Companies issuing shares | calm stocks beating volatile ones over the next year | 6.0 | 3.9 | +19.6% | -8.6% |
| Companies with two or more warnings | the average stock over the next year | -3.6 | -4.4 | +0.1% | +20.8% |
| Buyers among insiders trading | the average stock over the next year | 3.6 | 3.4 | +21.3% | +8.8% |
| Short interest in Industrials, by value | Industrials against the average stock, next 3 months | -3.2 | -5.1 | -1.0% | +1.6% |
| Credit spread above its low | the past year's winners over the next year | -3.7 | -4.3 | -1.6% | +9.4% |

No conditional relation passed: none of the 21 inputs pays reliably more where
size, volatility, short interest, momentum, cheapness or debt is high than
where it is low. The scan also reads off **what the model learned** about each
input alone. It places the cheapest tenth of stocks by earnings yield at 0.70
of the way up its ranking and the dearest at 0.25, and the least volatile
tenth at 0.56 against 0.24 for the most. For momentum and for distance from
the 52-week high it likes the middle and marks down both ends.

Every relation is kept from the scan that first passed it, with how it fares in
the scans after: one that goes on passing as months are added is worth more
than one that passed once. The 73 are on record from 2 December 2026.

```
cg scan --run          # scan afresh, and record what passed
cg scan                # the last scan: what passed, what chance finds, what the model learned
cg scan --all          # the strongest pairs tried, passed or not
```

### Studying a condition

The **Study** tab (and `cg study run`) answers one kind of question: when stocks
were in some state, what happened next? Describe the state as a condition:

```
flg_auditor > 0
growth(shi_ratio, 3) > 1 and shi_ratio > 5%
sector_avg(mom_6_1) < -20% and pct(mom_6_1, sector) > 0.8
```

At each month end the stocks meeting it are set against the ones that don't,
over the next 1, 3, 6 and 12 months. Returns run from the close after the month
end, as the backtester trades, before costs. Three comparisons, each with a
t-statistic:

- **against the rest**: their average return less the other stocks';
- **against comparable stocks**: less the stocks of the same sector and size
  that didn't meet it, so a gap isn't just "small companies" or "energy";
- **against stocks the model scored alike**: what the condition says that the
  model's inputs don't already.

The result also comes for each half of its months and for small, mid-sized and
large companies, with a chart of when the gap opened and closed and the stocks
meeting the condition now. A month counts only when at least five stocks met
the condition and five didn't.

A condition can use 50 measures, each as it was known at the month end: the
models' 21 inputs in their own units, the signals on trial (insider trades,
annual-report changes, earnings, share issuance, short interest, red flags,
customers),
the sector, size and price, and where the averaged model ranked the stock.
`cg study measures`, or the tab's third page, lists them with the month each
begins. Comparisons are joined with `and`, `or` and `not`, and `20%` means 0.2.
A few functions do the rest: `pct(x)` is a stock's standing among that month's
stocks (`pct(x, sector)` within its sector); `prev`, `change` and `growth` look
n months back; `sector_avg` and `market_avg` average over the sector or
everything. `--among` keeps both sides of the comparison to some group, and
`--entered` counts a stock only in the month it starts to meet the condition.
The stocks are the ones the models rank: at least $5 a share, $300M of market
value and $2M traded a day, without financials and real estate. A condition is
parsed, never executed: anything but measures, numbers, comparisons and those
functions is refused.

The measures sit in a panel of every ranked stock at every month end (575,000
rows from the end of 1998), kept in `data/observatory/` and rebuilt by the
scheduler each morning in about half a minute, with the gauges. A study then
takes under a second.

Run on the questions this project had answered with studies built by hand, it
gives the same answers (gaps are a year, against the rest, to October 2026):

| Condition | Over the next | Months | Gap | t | Against comparable | t | Against scored alike | t | First half | Second half |
|---|---|---|---|---|---|---|---|---|---|---|
| `flg_auditor > 0` | month | 255 | -6.1% | -3.0 | -5.8% | -3.1 | -5.0% | -2.6 | -3.3% | -8.9% |
| `flg_warnings >= 2` | month | 255 | -6.6% | -2.9 | -6.6% | -3.2 | -5.6% | -2.8 | -5.1% | -8.0% |
| `flg_exit > 0` | month | 255 | +3.4% | 2.5 | +2.2% | 1.7 | +3.2% | 2.6 | +3.0% | +3.8% |
| `pct(fil_risk_new) > 0.8` | 3 months | 236 | -2.4% | -3.3 | -2.8% | -4.0 | -2.4% | -3.3 | -2.1% | -2.7% |
| `pct(iss_shares_1y) > 0.9` | 3 months | 321 | -7.4% | -3.4 | -5.9% | -3.2 | -4.1% | -2.7 | -9.7% | -5.2% |
| `pct(shi_ratio) > 0.8` | month | 106 | -0.9% | -0.2 | +0.2% | 0.0 | +0.4% | 0.1 | -0.2% | -1.6% |
| `growth(shi_ratio, 3) > 1 and shi_ratio > 5%` | 3 months | 101 | -7.2% | -2.2 | -8.0% | -2.9 | -6.9% | -2.5 | -11.3% | -3.1% |

The first six repeat [Red flags](#red-flags), [Company filings](#company-filings),
the issuance result under [Machine learning](#machine-learning) and
[Short interest](#short-interest-finra); they differ by a few tenths because
those compared with the average stock and these with the stocks that didn't
meet the condition. The last is new, and shows what the page is for. Heavily
shorted stocks as a group did nothing, but the two dozen a month whose short
interest had doubled in three months lagged by 7% a year, mostly among
companies under $2bn (-12%, t -3.0). It is also weaker in the second half of
its eight years (t -0.7), and was one of a handful of ideas tried the same
afternoon. That makes it worth recording and watching, not worth believing yet.

### Findings

Try enough conditions and one will look strong by chance. Three things guard
against being fooled:

- **Every look is counted.** Each different condition studied, from the tab, the
  command line or Ask, is noted. A study says how often chance alone gives a
  t-statistic that large, and how often as the best of the conditions looked at
  since the last finding. That second figure is an upper limit, since conditions
  tried one after another are related.
- **Both halves are shown.** A pattern that lives in only half of its history
  says so on the page.
- **A finding is judged on what came after.** Recording one keeps the condition
  exactly as it was, the result as it stood, the number of looks it was the best
  of, and the last close in the data. The **Findings** page then shows the same
  condition on month ends after that close only: months that could not have
  shaped it. Unlike the [Track record](#track-record), these are worked out from
  the lake each time, not stored; what is fixed is the condition and the date.

A finding that stops working can be dropped. It stays in the record, marked, so
that giving up is on the record too.

The record was started on 2 December 2026 with four findings from the earlier
studies, each noted with the conditions its study had looked at: two or more
warnings (the best of 9), risk factors rewritten (of 3), heavy share issuers
(of 2) and the model's worst fifth. Their months since begin with the December
2026 month end.

```
cg study run "flg_warnings >= 2" --horizon 1
cg study run "ins_buyers_3m >= 3" --among "marketcap < 1000" --entered
cg study run "pct(fil_risk_new) > 0.8" --save "risk rewrite" --note "from the filings study"
cg study measures          # what a condition can use
cg findings                # every finding: when found, and since
cg findings show NAME
cg findings looks          # the conditions looked at lately
cg findings drop NAME
```

Findings live in `data/findings.db`. Like the portfolio and the track record,
it can't be recomputed, so include it in backups.

## One company

The **Company** tab (and `cg company TICKER`) gathers what is known of one
company on one page:

- **Who it is**: sector, industry, exchange, where it is based, when it was first
  priced, and links to its website and its SEC filings.
- **How the stock has done**: its price, or the growth of $100 against SPY with
  dividends reinvested, over a year, five, ten or all of it; returns over a
  month to five years beside SPY's; the past year's volatility and beta.
- **Ten years of results**, each year as first reported: revenue and its growth,
  gross, operating, net and free-cash-flow margins, return on invested capital,
  net debt, EPS, the dividend, and the change in the diluted share count
  (buybacks below zero, dilution above), with a chart of the margins.
- **Its valuation against its own history**: P/E, EV/EBITDA, EV/EBIT, P/S and
  P/B now, their median and 10th to 90th percentiles over ten years, the share
  of days in those years they were lower, and the share of stocks lower today.
  Apple at the close on 3 December 2026: a P/E of 38.1, higher than on 95% of
  days in its past ten years (median 27.5) and than 77% of stocks.
- **What the price assumes**: a discounted cash flow run backwards. The
  business, its market value and its debt less its cash, is taken to be worth
  the cash it will make. Its cash margin is free cash flow before interest and
  after the pay it gives in shares, of revenue, and its usual one is the median
  of its past five fiscal years. At that margin the price gives the growth a
  year its revenue needs for ten years, slowing to 2.5% a year for ever after,
  each year discounted at the 10-year Treasury yield and 4 points. Set against
  it: its growth over three, five and ten years, the margin the price needs at
  its growth of the past five, and how often companies with as much revenue
  have grown that fast over ten years since 1993, from Sharadar's annual results
  with delisted companies. A grid gives the growth needed at other margins and
  at a point more or less of discount. Coca-Cola at the close on 3 December
  2026, discounted at 9.1%: at its usual cash margin of 23.1% the price needs
  revenue to grow 14.0% a year for ten years, against 7.7% a year over its past
  five; of the 1,634 times a company with $25bn to $100bn of revenue was still
  reporting ten years on, 3% had grown that fast. Nvidia's price needs 11.6% a
  year at its margin of 38.9%, which 3% of companies with over $100bn of revenue
  have managed; at their median growth, 1.4% a year, it would need a margin of
  83.8%. UnitedHealth's is met even if its revenue shrinks 1.3% a year.
- **Against its peers**, found by what it is rather than a sector code: the
  companies whose annual reports describe a business most like its own, and the
  stocks whose moves, the market's part aside, have been most like its own (a
  correlation of 0.3 or more, among the ten closest), each with why. Beside them
  its chain: the customers its report names, the suppliers whose reports name
  it, and the companies its report names, or whose reports name it, twice or
  more. Each has its market value, the past four quarters' revenue and its
  growth, margins, return on invested capital, P/E, EV/EBITDA, P/S and the past
  year's return, and in words the company is set against the median of its
  peers. Coca-Cola at the close on 3 December 2026: Monster, Keurig Dr Pepper,
  PepsiCo, Coca-Cola Consolidated and 11 more; an operating margin of 30.0%
  against their median of 15.4%, the 2nd highest of 15, and a P/S of 8.0
  against 2.8. UnitedHealth's peers are Molina, Elevance, Cigna, CVS and 8 more;
  its revenue grew 3.3% on the year before against their median of 14.4%, the
  3rd lowest of 13, and its P/E is 20.5 against 27.3.
- **What the signals say**: every measure the Study tab can use, from momentum
  and value to insiders, the annual report, short interest, red flags and the
  model's score, at the latest close and a year before, each with the share of
  the stocks the models rank that it is higher than. In words: where the model
  ranks it, any warnings in force, and the measures on which it is in the top or
  bottom tenth. Apple on 3 December 2026: the model's middle fifth (0.54) of
  1,764 stocks, one warning (its risk factors much rewritten), and among the
  lowest tenth for volatility and for the share of its stock sold short.
- **What its reports newly say**: the risk passages in its latest annual report
  that nothing in the report before comes close to in meaning, the least like
  anything before first, each with the theme the Reports tab sorted it into and
  how many companies added to that theme this year against the five years
  before; then the risks its quarterly reports added since the annual report
  before that, so a risk first raised mid-year shows where it was raised.
  Nvidia's annual report of February 2026 newly says 15 passages, the least
  like anything before on the partnership with OpenAI it was then negotiating;
  its 10-Q of August 2026 adds guarantees of leases at the PORTS Technology
  Campus, and what follows if OpenAI doesn't perform its obligations.
- **Whom it is connected to**: the stocks whose moves have been most like its
  own, the companies whose annual reports read most like it, those its report
  names and those naming it, and its large customers and the companies that
  name it as theirs. Nvidia is named as a large customer by Fabrinet (16.3% of
  its revenue); Skyworks' report names Qorvo 38 times.
- **Its quarterly results**, as reported, for the past three years.

What to keep in mind:

- **A ratio below zero isn't meaningful.** A P/E while the company makes losses,
  or a P/B with equity below zero, is left out of the history and the
  comparisons, so "now" is empty while it lasts.
- **A margin needs revenue above zero, and a return needs invested capital
  above zero.** Sharadar's return on invested capital divides by the average
  invested capital, which for some companies is below zero (Oscar Health's and
  Privia Health's), so its sign means nothing; it is left out of the years and
  the peers alike.
- **The discount rate is a choice.** The 10-year Treasury yield and 4 points is
  a rate for the market as a whole, not the company's own cost of capital. The
  grid shows a point either side: for Coca-Cola, each point moves the growth
  needed by 2.3 to 2.4 points.
- **Pay in shares is counted as pay.** Taking it off is why Snowflake's and
  Amazon's cash margins are below zero over their past five years. At such a
  margin no growth gives the price, and the page says the price counts on the
  margin rising, with the margin it needs at the company's past growth.
- **Not for banks, insurers or REITs.** A bank's debt is part of its business,
  and a REIT's spending on property is mostly buying more of it, so free cash
  flow says little of what either is worth; the page says so instead.
- **The base rates count those still reporting.** A company bought, merged or
  failed within ten years is counted as starting but left out of the shares,
  and the bands are in dollars of the day, not adjusted for inflation.
- **Peers need the reports.** Who reads alike and who sells to whom are worked
  out from the annual reports on the server; on the worker or the sample only
  the stocks that move alike are peers, and the page says what it hasn't looked
  at. A peer not priced in the ten days before the latest close is left out,
  and named.
- **A share count from before listing isn't compared.** It is often a private
  company's: Rivian's was 101,000 for 2020, before it listed, and 204 million for
  2021. The change against a year that ended before the first price is left
  out.
- **Other currencies are converted** at Sharadar's rate for each year, and the
  page says so. A foreign company's figures come from its 20-F or 40-F, which
  may lack some (Taiwan Semiconductor's has no diluted share count).
- **The signals cover only the stocks the models rank**: ordinary US common
  stock of at least $5 a share, $300M of market value and $2M traded a day,
  without financials and real estate. Taiwan Semiconductor (an ADR) and
  JPMorgan aren't among them, and the page says so.
- **A tie isn't an extreme.** Most stocks have no insider buyers, so having none
  doesn't put a stock in the bottom tenth: that needs a value lower than nine in
  ten of the others.
- **The page prepares nothing itself.** The measures and what moves with what
  are prepared by the scheduler each morning, and the reports' index, themes and
  connections once a month on the server; a part not yet prepared says so. The
  reports are indexed only on the server, so on the worker or the sample those
  parts say that instead.

```
cg company AAPL     # all of it, as text
```

## Research

The web UI's **Screener** tab ranks the universe as of the latest close: what to
trade next. The **Backtest** tab runs a strategy over history, saves the run, and
compares saved runs. Pick the strategy and its parameters in the sidebar. The
same things work from the command line:

```
cg strategies                                    # strategies and their parameters
cg screen stock-factors
cg backtest etf-rotation --set universe=sectors --set top_n=2
cg runs
```

Two example strategies:

- **`stock-factors`**: US common stocks ranked on an equal mix of momentum
  (12-month return skipping the last month), value (EBIT / EV and book / market)
  and quality (gross profit / assets). Holds the top 20, equally weighted,
  rebalanced monthly. A holding is kept while it ranks 40th or better, to cut
  turnover. Eligible: price at least $5, market cap at least $300M, average daily
  dollar volume at least $2M. Banks, insurers and REITs are excluded by default.
- **`etf-rotation`**: holds the three funds with the strongest average 3, 6 and
  12-month total return. The default list covers US large, tech and small caps,
  developed and emerging markets, REITs, Treasuries, credit, gold and
  commodities. A pick that isn't beating T-bills (BIL) is held as T-bills
  instead. Two optional settings use Treasury yields: see
  [Treasury yields](#treasury-yields).

How the backtester avoids flattering itself:

- Signals use closing prices on the signal date. Trades fill at the next day's close.
- Fundamentals are the as-reported trailing twelve months (`ART`), used only
  once the filing date has passed. A test rewrites everything after a signal
  date and checks that the ranking doesn't change.
- Delisted companies stay in the universe while they traded. A holding that
  delists is held as cash at its last price until the next rebalance, which
  slightly flatters results for bankruptcies.
- Costs are charged on everything bought and sold (10 bps per side for stocks,
  5 for ETFs by default). Turnover and costs are in the statistics.
- The benchmark is SPY. Sharpe ratios are measured against BIL.

Caveats: sector and exchange come from the current `tickers` table, not as they
were at the time. Prices go back to the end of 1997, so after the 12-month
lookback a stock backtest covers 1999 onward: about 335 monthly rebalances
through the dot-com bust, 2008, 2020 and 2022. Many ETFs start later, and BIL
(the T-bill fund used as cash and as the risk-free rate) only in May 2007.
Before then its returns are modelled from the 3-month Treasury yield (see
[Treasury yields](#treasury-yields)), so cash earns interest and Sharpe ratios
are measured against T-bills over the whole history.

Each run is saved under `data/runs/<run id>/`: `run.json` holds the parameters,
the code commit, the data versions and the statistics. Parquet files hold the
daily returns, rebalances, holdings and quintile analysis. A strategy is a class
in `src/crispyguide/research/strategies.py` with `rank`, `select` and `prices`
methods. Add it to `STRATEGIES` and it appears in the CLI and the web UI.

## Treasury yields

The `rates` table holds the U.S. Treasury's daily par yield curve: what a
Treasury of each maturity from one month to thirty years yielded at that day's
closing prices, one row a day since 1990, in percent a year (`yield_3m`,
`yield_2y`, `yield_10y` and so on). `cg update` refreshes it with everything
else; `cg rates` prints the latest curve.

It comes straight from the Treasury, which publishes it at about 3:30 pm Eastern
each trading day, with a list of its files and a checksum for each. A refresh
reads the list and downloads only files that changed (most days about 20 KB),
checks each against its checksum, and refuses a file with yields outside 0-25%
or one that ends before what is already held. No account or key is needed, and
the figures are U.S. government work in the public domain.

The yields that cash returns and backtests rest on come from the Treasury
because it is the original publisher. What it doesn't publish (volatility,
credit spreads, the economic releases) comes from FRED: see
[Economic data](#economic-data-fred).

What the yields are used for:

- **T-bills before 2007.** The T-bill fund (BIL) is the cash holding and the
  risk-free rate, and it only began in May 2007. Before that its return is
  modelled: each day earns the previous close's 3-month yield for the calendar
  days since, less 0.14% a year. Checked against the real fund from 2007 to
  2026, the 3-month yield alone runs 0.14% a year above it, which is the fund's
  fee, and the two move together month by month (correlation 0.94). So from
  1999 to 2007 cash in a backtest earns what T-bills paid (1-6% a year), the
  ETF rotation's cash filter compares momentum with that rather than with
  zero, and Sharpe ratios are measured against it.
- **`carry`** (ETF rotation, off by default): adds to each bond fund's momentum
  score a multiple of what it yields over T-bills, using the Treasury yield
  nearest what the fund holds (TLT the 20-year, IEF the 7-year, LQD the
  10-year). It favours bonds when long yields are well above short ones and
  counts against them when the curve is inverted.
- **`curve_filter`** (ETF rotation, off by default): while the 10-year yields
  less than the 3-month, an inverted curve, stock funds are replaced by
  T-bills.

Both settings read the curve published on the signal date, which is out before
the stock market closes. `cg sweep run etf-rotation --preset rates` tests them
across 72 variants.

What changed, and what didn't (1999 to 2026, after costs):

| | Cash earning nothing before 2007 | T-bills throughout |
|---|---|---|
| SPY, Sharpe ratio | 0.47 | 0.42 |
| Stock factors | CAGR 8.0%, Sharpe 0.39, drawdown -64% | CAGR 8.0%, Sharpe 0.35, drawdown -64% |
| ETF rotation, default | CAGR 8.4%, Sharpe 0.57, drawdown -28% | CAGR 9.1%, Sharpe 0.55, drawdown -21% |
| ETF rotation, 5 funds on 6-month momentum | Sharpe 0.74, drawdown -18% | CAGR 10.0%, Sharpe 0.71, drawdown -17% |
| ML stocks, 20 names (from 2001) | CAGR 9.9%, Sharpe 0.45 | CAGR 9.9%, Sharpe 0.42 |

Every Sharpe ratio is lower, SPY's included, because the bar is no longer zero
for the first eight years. The rotation is the one strategy whose returns
change: in 53 of its 101 months before mid-2007 it held some T-bills, which now pay,
and its cash filter no longer waves through funds that were merely positive
while T-bills paid 5%. The standard sweep's conclusions hold: the same variant
is best (five funds on 6-month momentum, alpha 5.3% a year, p 0.006 as the best
of 280) and 4 variants survive the luck correction, where 5 did.

The two settings were tested by comparing variants that differ in nothing else,
across nine combinations of portfolio size and lookback. Neither earns a place:

- The curve filter costs half a point of return a year for a drawdown 1.2
  points shallower, and raises the Sharpe ratio in only 3 of the 9. An inverted curve
  has come before recessions, but by a year or two, and stocks rose through most
  of 2006-07, 2019 and 2023-24 while it was inverted.
- Carry leaves returns unchanged and raises the Sharpe ratio by about 0.02 at a
  weight of 2 or 4: the right direction, far inside the noise.

So both stay off. What Treasury yields contribute is the honest cash return, not
a timing signal.

## Economic data (FRED)

The `macro` table holds a dozen series from FRED, the St. Louis Fed's data
service, from 1990. It is optional: set `FRED_API_KEY` in `.env` (a free key
from fred.stlouisfed.org) and `cg update` refreshes it with everything else;
without a key it is skipped. `cg macro` prints the latest of each series.

This product uses the FRED® API but is not endorsed or certified by the Federal
Reserve Bank of St. Louis. FRED's terms of use place conditions on what may be
done with what its API serves, and some series belong to third parties; read
them before turning this on.

| Series | What it is |
|---|---|
| `VIXCLS` | VIX: the S&P 500's expected volatility |
| `BAA10Y` | Baa corporate bond yield over the 10-year Treasury (Moody's): credit stress, with a long history |
| `BAMLH0A0HYM2`, `BAMLC0A0CM` | High-yield and investment-grade bond spreads (ICE BofA). FRED serves only the last three years |
| `DFF` | Federal funds rate |
| `T10YIE` | Inflation expected over the next 10 years, from Treasury prices (from 2003) |
| `ICSA` | New claims for unemployment benefit, weekly |
| `UNRATE`, `PAYEMS` | Unemployment rate; jobs on nonfarm payrolls |
| `CPIAUCSL`, `CPILFESL` | Consumer price index, all items and excluding food and energy |
| `INDPRO` | Industrial production |

Adding a series is one line in `SERIES` in `src/crispyguide/fred.py`.

**Nothing is readable before it was public.** Economic releases are revised,
sometimes for years: a month's payroll figure has had up to 24 published values.
A backtest that used today's figure for 2008 would know more than anyone did at
the time. So the table keeps every version FRED has on record, one row each:

```
series, date, value, known_from, known_until, date_estimated
```

`date` is the period the figure is for (the day, the week ending, or the month
beginning). `known_from` to `known_until` is when that value was the published
one; `known_until` is empty for the value that stands today.

```sql
-- today's figures
SELECT date, value FROM macro WHERE series = 'UNRATE' AND known_until IS NULL;
-- the unemployment rate as it was known on 2008-10-01
SELECT date, value FROM macro WHERE series = 'UNRATE'
  AND known_from <= DATE '2008-10-01'
  AND (known_until IS NULL OR known_until >= DATE '2008-10-01');
```

In research code, `Dataset.macro_asof(series, day)` is that second query, and
`Dataset.macro(series)` is the headline figure at each close: the newest
period's value as last published by then.

`date_estimated` marks rows whose `known_from` is assumed, not recorded:

- Market series (the first six) are never revised. Each day's value counts as
  known from the next business day, which is when the morning update can first
  have it.
- FRED's record of a release's versions starts somewhere: for weekly claims in
  May 2009, for consumer prices excluding food and energy in late 1996. Earlier
  figures are the oldest version on record, dated by the release's usual delay
  (five days for claims). The other monthly releases are on record for the
  whole period.

### Two filters built on it, and what they add

Two settings on the ETF rotation read this data. Both are off by default.

- **`credit_filter`**: while corporate bonds' yield over Treasuries (the Baa
  spread, averaged over a month) is at least this many percentage points above
  its low of the past year, stock and corporate bond funds are replaced by
  T-bills. Spreads widen when lenders grow afraid of defaults.
- **`jobs_filter`**: while the unemployment rate's 3-month average is at least
  this many points above its low of the past year, stock funds are replaced by
  T-bills. At 0.5 this is the Sahm rule, which has come early in every US
  recession since 1970. It is worked out from the figures as published at the
  time: on those it turned on in July 2001, May 2008, May 2020 and August 2024.

`Dataset.credit_stress()` and `Dataset.jobless_rise()` give the two readings at
each close, and the screen says where each filter in use stands.
`cg sweep run etf-rotation --preset macro` tests them across 144 variants. The
thresholds were chosen by how often each filter is on, before any backtest.

Each row compares variants that differ in nothing but the filter, across nine
combinations of portfolio size and lookback (1999 to 2026, after costs):

| Filter | Acts at | On, share of days | Return a year | Sharpe ratio | Deepest drawdown | Better Sharpe in |
|---|---|---|---|---|---|---|
| Credit | 0.5 points | 28% | -0.7 pts | -0.02 | 1.1 pts deeper | 1 of 9 |
| Credit | 0.75 | 14% | -0.4 pts | -0.02 | 0.3 pts deeper | 1 of 9 |
| Credit | 1.0 | 7% | -0.2 pts | -0.01 | 0.1 pts shallower | 2 of 9 |
| Jobs | 0.3 | 26% | -1.8 pts | -0.08 | 0.2 pts shallower | 0 of 9 |
| Jobs | 0.5 (the Sahm rule) | 17% | -1.3 pts | -0.05 | 0.2 pts shallower | 0 of 9 |
| Jobs | 0.7 | 15% | -1.2 pts | -0.05 | 0.2 pts shallower | 0 of 9 |

Neither earns a place, and the best of the 144 variants has both off. The
reason is the same for both:

- **The rotation is already out.** Its own rule, holding T-bills in place of any
  fund that isn't beating them, had left stocks before either filter spoke: with
  no filter the default rotation made 9% in 2008.
- **The filters stay on through the recovery.** Unemployment and credit spreads
  peak after the stock market has turned. The jobs filter was on from May 2008
  to July 2010 and from May 2020 to May 2021, and cost the default rotation 15
  points in 2009, 18 in 2020 and 10 in 2021. The credit filter at 0.5 cost it
  over 10 points in each of 2009, 2010 and 2020.
- **Where they helped is smaller.** The credit filter added 15 points in 2000,
  6 in 2008 and 13 over 2015-16; the jobs filter 6 in 2002 and under 4 in 2008.
  Over the 28 years, on the default rotation, the credit filter at 0.5 was ahead
  in 4 and behind in 8, and the jobs filter at 0.5 ahead in 2 and behind in 5.

This is the result the yield-curve filter gave. Each of these indicators does
mark bad times for stocks; none adds to a momentum rule that reads the bad times
from prices, sooner.

## Insider trades

Sharadar's `insiders` table (SEC Forms 3, 4 and 5, from 2008) is in the lake and
the daily update. What counts here is **a decision to buy or sell ordinary shares
in the market**: Form 4 purchases (`P`) and sales (`S`), from the day the filing
was made, typically two days after the trade. Left out:

- option exercises, grants, tax withholding and gifts, which are not trades, and
  restated filings, which repeat ones already counted;
- purchases where four or more insiders bought the same day at the same price,
  purchases far from that day's market price, and purchases in a stock's first
  year: these are offerings where insiders are allocated shares. Without this
  rule the "biggest clusters of insider buying" are IPOs and bank conversions.

Counts of different insiders are the dependable measure. Filings contain typing
errors ($100,000 a share, fifty million shares), so purchases are valued at the
day's close and anything built on values is capped at 5% of the company.

**What the data shows (2008 to 2026).** Buying by officers and directors is
followed by better returns only in smaller companies. Among those of $50M to
$1bn, stocks with such buying in the past three months beat their universe's
average by 3-4% a year (t about 3); above $1bn the difference is nil or
negative. That is real but not enough to trade on: the `insider-buys` strategy
(up to 30 small companies with two or more officer or director buyers, 25 bps a
side) returned 6.8% a year against 8.9% for the small-company fund IWM and
11.3% for SPY, and no variant in its sweep beat SPY. Small companies lagged
large ones over the period, and costs took 1.6% a year.

- **`insider-buys`** strategy: as above; `min_buyers`, `window_months`,
  `officers_only`, and `min_mcap` / `max_mcap` set what qualifies. Slots with
  nothing eligible stay in T-bills. Sales are ignored: insiders sell for many
  reasons but buy for one.
- **Model inputs**: five insider signals are built for the models, but as
  *candidates* (see Machine learning): they did not improve XGBoost's ranking
  in its universe of larger, liquid companies, so the models don't use them.
- **Your stocks**: the Portfolio tab shows insider buyers and sellers over six
  months for each holding and watchlist stock.

## Company filings

Published research ("Lazy Prices") finds that companies whose annual reports
change a lot from one year to the next go on to underperform. A pilot tested
that on the 814 companies that have been in the S&P 500 at some time since 2010,
delisted ones included: 11,777 annual reports from the 808 of them that filed any.
The full corpus covers every company the models could rank: ordinary US shares
worth $300M or more at some time since 2006, about 8,000 companies, with their
annual reports from 2006 on. That is the first year reports had a risk-factors
section, so the first year-on-year comparison is 2007.

```
cg filings status     # what is held and measured
cg filings fetch      # download the reports not yet held (resumes; needs CG_SEC_CONTACT)
cg filings measure    # compare each report with the same company's previous one
cg filings embed      # on the GPU worker: what is new in each risk section, by meaning
cg filings study      # did the companies that changed most do worse?
cg filings study --by-size   # the same, for small, mid-sized and large companies
```

The pages under [What companies are saying](#what-companies-are-saying) and the
report half of [How things are connected](#how-things-are-connected) need five
more steps on the server after those, in this order:

```
cg filings index             # every report's text, and what is newly said, into data/filings
cg filings themes --build    # sort the newly said passages into themes
cg filings themes --name     # title them with Claude (needs ANTHROPIC_API_KEY; costs money)
cg filings customers --build # each report's business description and customer sentences
cg filings kinship --build   # who reads alike, and who names whom
```

`customers --build` reads every report once from the NAS (all 80,518 took 24
minutes) and keeps its description of the business and the sentences that may
name a customer on the server's disk (645 MB, `data/filings/business/`); after
that only new reports are read, and finding the links again takes about three
minutes. The links go into the lake as `customer_links`.

**The quarterly reports** are a corpus of their own, under `filings/quarterly/`
on the NAS, for the same companies from 2006 on, and need the annual index and
themes first:

```
cg filings quarterly --fetch   # download the 10-Qs not yet held (resumes; needs CG_SEC_CONTACT)
cg filings quarterly --build   # read them, find the risks each adds, count them by theme
cg filings quarterly           # what is held and read
```

The first fetch took 17 hours and 253,788 requests to the SEC for 242,722
reports (about 25 GB), 3,063 of them found under a company's earlier SEC number
as the annual reports are. `--build` reads each report once from the NAS for its
discussion and its risk factors, kept on the server's disk (2.1 GB,
`data/filings/quarterly/`; all of them took 31 minutes), then judges what each
adds. A risk passage is said before when 60% of its runs of five words are in
the company's latest annual report, filed within the 400 days before, or in its
quarterly reports since; the rest are embedded and set against that annual
report's passage vectors and what the year's earlier quarters added, with the
same closeness as the annual comparison. Judging all of them took 28 minutes on
the server (Metal); after that only new reports are read and judged.

**Once a month, all of it.** `cg filings refresh` runs every step in order:
fetch (with the reports under earlier SEC numbers, below), embed, measure,
index, themes, names, customers, quarters (the new quarterly reports fetched,
read, judged and counted), kinship. The scheduler runs it once a month in a process
of its own, after the day's other work, and writes what it did to
`data/filings/refresh.log`; `cg filings status` says when it last finished. A
step that fails stops the run and is recorded, and the scheduler tries again
the next day; every step picks up what the last attempt finished. The server
embeds the month's new reports itself, on its own processor: they are a few
hundred, against the 79,000 the GPU worker did at first.

Most of the hours go on the NAS. `index`, `measure` and `embed` each read small
files for every report, and the NAS serves about 45 of them a second however
many workers ask, and its mount drops for a minute or two under sustained
reading. So they read with few workers, try a failed read again, stop rather
than keep a table with more than 1% of the reports unread, and pick up where
they stopped when run again.

**Theme titles.** `themes --name` sends each theme's distinctive words and a
dozen of its most typical passages to Claude (Opus 5.5, `CG_THEME_MODEL` to
change it) and keeps the title and sentence that come back. A title is
remembered with its theme's centre, and a theme that hasn't moved keeps it.
`themes --build` starts from the last themes (`--afresh` from scattered
passages), so after the first month only the few that moved are asked about. A
run stops asking once it has spent `CG_THEME_BUDGET_USD` (default $10); the
themes left keep their words. Titling all 300 the first time cost $3.40; a
build after that asked about ten, for $0.11.

**Reports under an earlier SEC number.** A company that reorganises (a new
holding company, a merger of equals) registers with the SEC afresh, and its
earlier reports stay under the old number, while the data vendor lists only
the new one. The fundamentals record the day each annual report was filed,
and the SEC publishes a list of every filing by quarter: a registrant that
filed annual reports on the days the company's own number has none is a
candidate. It is taken when its name is the company's ("EXXON MOBIL CORP" for
ExxonMobil Holdings); under another name (Google, for Alphabet) only when the
company's own first report uses that name, because companies that file on the
last day allowed share their days with hundreds of others. Its reports are
kept as the company's own. A report two companies filed jointly (Southern
Company with the gas company it bought) is kept for the one still trading.

**One ticker per company.** The data vendor lists some companies under several
tickers: one from before a bankruptcy and one after (EKDKQ and KODK for Kodak),
or one per share class (GOOGL and GOOG). The fetch keeps one, still trading and
of the class the models rank (KODK, GOOGL), and gives it to every report of the
company held, so its reports, and its measures in the lake, go by the ticker it
trades under.

`cg filings fetch --universe pilot` keeps to the S&P 500 set, and `--since` sets
the first filing date. A company fetched in full in the past five days, from a
start date at least as early, isn't asked about again, and ten failed requests in
a row stop the run, so the SEC is never asked thousands of times for nothing.

- **Fetching.** Reports come from the SEC's EDGAR service, which is free and needs
  no key but asks every automated client to say who it is. Set `CG_SEC_CONTACT`
  in `.env` to a name and an email address; it is sent to the SEC with each
  request and nowhere else. The client makes 5 requests a second, half the SEC's
  limit. Companies are found by the SEC number in Sharadar's `tickers` table.
- **Storage.** Raw reports (compressed) and their parsed sections live on the NAS
  under `filings/`; the small table of measurements is copied to
  `data/filings/changes.parquet`, so everything downstream works without the NAS.
- **Measuring.** For the whole report and for its risk-factors (Item 1A) and
  management-discussion (Item 7) sections: cosine similarity of word counts and
  the share of distinct words in common, each against the previous year's report.
  1 is identical; a rewritten section scores lower.
- **Testing.** Each month end, companies are placed by their latest report, if it
  was filed before that day and within the past year, and split into fifths by
  similarity. The study reports each fifth's next-month return against the
  average, and the gap between the most and least changed.
- **By meaning.** Word counts miss a risk that is reworded and catch boilerplate
  that is merely reshuffled. `cg filings embed`, run on the GPU worker, cuts each
  risk section into passages, embeds them (all-MiniLM-L6-v2), and matches each
  passage to its closest one in the previous year's report: `risk_new_share` is
  the share of this year's passages with no close match (new risks), and
  `risk_dropped_share` the share of last year's that disappeared. The full
  corpus takes two hours on an RTX 4070 Ti; `cg filings measure` then folds the
  results in.

What the full corpus found (7,779 companies, 79,362 reports, 66,909 of them with
a previous year's risk section to compare; 237 months from 2007 to 2026, about
2,265 companies worth $300M or more placed each month; returns are a year, before
costs, against the average of all placed companies):

| Measure | Most changed fifth | Least changed fifth | Gap | t | Gap in the pilot |
|---|---|---|---|---|---|
| Whole report, word counts (`sim_cosine`) | -2.6% | +1.8% | 4.3% | 2.9 | 0.1% |
| Management discussion, word counts (`mdna_cosine`) | -2.6% | +1.2% | 3.8% | 2.5 | -1.2% |
| Risk section, share of new passages (`risk_new_share`) | -2.7% | +0.7% | 3.4% | 3.0 | 2.9% |
| Risk section, word counts (`risk_cosine`) | -2.3% | +0.5% | 2.8% | 2.6 | 3.4% |
| Risk section, similarity by meaning (`risk_semantic`) | -2.2% | +0.2% | 2.3% | 2.1 | 1.2% |
| Risk section, words in common (`risk_jaccard`) | -2.1% | +0.2% | 2.3% | 2.1 | 2.0% |
| Risk section, share of dropped passages (`risk_dropped_share`) | -1.4% | +0.1% | 1.5% | 1.3 | 0.6% |

The same gap by the companies' market value on the day they were placed
(`cg filings study --by-size`; t-statistics in brackets; about 1,100, 750 and 400
companies a month):

| Measure | $300M to $2bn | $2bn to $10bn | Over $10bn |
|---|---|---|---|
| Whole report, word counts | 6.4% (2.9) | 2.0% (1.5) | 0.4% (0.3) |
| Management discussion, word counts | 6.2% (2.8) | 1.2% (0.9) | 0.6% (0.5) |
| Risk section, share of new passages | 5.7% (3.9) | 1.7% (1.3) | 2.3% (2.0) |
| Risk section, word counts | 4.7% (3.0) | 1.4% (1.2) | 1.3% (1.0) |
| Risk section, similarity by meaning | 4.3% (2.7) | 0.7% (0.5) | 1.5% (1.3) |
| Risk section, words in common | 3.5% (2.3) | 1.8% (1.6) | 0.9% (0.8) |
| Risk section, share of dropped passages | 3.1% (2.0) | -0.1% (-0.1) | 2.1% (2.0) |

The published finding holds across every company the models could rank. All seven
measures point the way the research said, and the strongest, the share of new
risk passages, clears the bar that the best of seven needs (a t-statistic near
2.7). Three things stand out:

- **It is the heavy rewriters that lag.** The most changed fifth trails the average
  company by 1.4% to 2.7% a year, while the other four fifths sit within about 1%
  of it (the one exception: the fifth whose whole report changed least, 1.8%
  ahead). A report that barely changed is not good news; one that changed a lot
  is bad news.
- **It is a smaller-company effect.** Among companies worth $300M to $2bn the gap
  is 3% to 6% a year. Above $2bn it is mostly indistinguishable from nothing.
- **What is new matters more than what is gone.** New risk passages are the best
  single measure; dropped passages are the weakest.

The pilot that came first (S&P 500 members: 11,777 reports, 200 months from 2010)
found the effect in the risk section only, and nothing in the whole report or the
management discussion: those are large companies, where the effect is weakest.

**From measurements to the models.** `cg filings measure` also publishes its table
in the lake as `filing_changes` (one row per report: ticker, filed, the measures),
so SQL, Ask and the worker's mirror all see it. Research reads it through
`Dataset.filing_changes(dates)`: each company's latest report filed before the
date and within the past year. Three of the measures are candidate signals for
the models (`fil_report_same`, the word-count similarity of the whole report;
`fil_risk_same`, the same for the risk section; and `fil_risk_new`, its share of
new passages): like the insider signals they are built and tested in every
training run, and given to the models that rank stocks only if they improve them.
`cg ml status` shows the comparison.

So far they don't. Among the stocks the models rank (about 1,600 a month have a
report to compare), the whole report's similarity and the share of new passages
each rank next month's returns on their own (mean IC 0.011 and 0.009, t 3.5 and
3.8), and they overlap with nothing the models already use (rank correlations of
0.1 or less). But that is a quarter of the models' own skill, and most of it is
one tail: the fifth with the most new risk text lagged the average stock by 2.3%
a year (t -3.3). Added to XGBoost over 246 months, the three signals left its
mean IC at 0.032, against 0.034 without them (t of the difference -0.7). A signal
that small could add about 0.002 at best, which is the size of this comparison's
standard error, so the test can't confirm it and the signals stay on trial.

## Red flags

Most of the models' skill is in spotting stocks to avoid, so the system also
watches for disclosures that have warned of trouble. Five count as warnings,
each for a year:

| Warning | From | What it means |
|---|---|---|
| Auditor changed | 8-K item 4.01 | The company's auditor resigned or was replaced |
| Accounts restated | 8-K item 4.02 | Earlier accounts can no longer be relied on |
| Listing notice | 8-K item 3.01 | Its exchange said a listing rule isn't met, or the listing moved |
| Shares sold privately | 8-K item 3.02 | Shares, or securities that become shares, sold outside a registered offering |
| Risk factors rewritten | Annual report | Among the fifth of reports with the most new risk passages ([Company filings](#company-filings)) |

The 8-K items come from Sharadar's `events` table, already in the lake; an event
counts from the day after its filing.

```
cg flags show AAPL TSLA      # what is in force now, and these stocks' warnings
cg flags study --by-size     # did flagged stocks go on to lag?
```

Every stock screen has a `warnings` column (Screener tab, `cg screen`, Ask), and
the Portfolio tab lists the holdings and watchlist stocks that carry any.

What the study found among the stocks the models rank (about 1,780 a month,
August 2005 to October 2026): next month's return, a year, less the average
ranked stock's, and less that of stocks the XGBoost model scored alike (the same
fifth of its ranking that month), which is what a flag says beyond the model.

| Flag | Stocks a month | Excess | t | Against stocks scored alike | t |
|---|---|---|---|---|---|
| Auditor changed | 64 | -5.9% | -3.0 | -4.6% | -2.6 |
| Accounts restated | 42 | -3.3% | -1.1 | -2.4% | -0.8 |
| Listing notice | 52 | -3.4% | -1.5 | -2.8% | -1.3 |
| Shares sold privately | 193 | -3.5% | -2.1 | -2.6% | -2.1 |
| Risk factors rewritten | 249 | -1.9% | -2.5 | -1.7% | -2.3 |
| Any warning | 492 | -1.8% | -2.2 | -1.3% | -2.2 |
| Two or more warnings | 88 | -6.2% | -2.9 | -5.0% | -2.8 |
| *Exit or restructuring costs (item 2.05)* | 121 | +3.2% | 2.5 | +2.9% | 2.5 |
| *Material impairment (item 2.06)* | 52 | +0.7% | 0.5 | 0.0% | 0.0 |
| *Debt came due early (item 2.04)* | 24 | +1.6% | 0.4 | +1.6% | 0.5 |

- **One warning says little; two say something.** About 5% of ranked stocks
  carry two or more, and they lagged by 6% a year, 5% against stocks the model
  already scored the same.
- **It is a smaller-company effect again.** Under $2bn, two or more warnings
  were followed by -9.2% a year (t -3.9; -7.5% against stocks scored alike, t
  -3.4). At $2bn and over nothing is distinguishable from zero.
- **The three in italics are not warnings.** They were tested with the others and
  pointed the other way or nowhere; companies that announce restructuring costs
  went on to do better than average.
- **Read it with the selection in mind.** Eight flags were tried. Three were
  dropped after the results, and private share sales were added after a first
  look, so the "two or more" figure is flattered. Only the change of auditor
  clears the bar for the best of eight on its own.

As inputs to the models the flags don't help: added to XGBoost over 255 months
they lowered its mean IC from 0.035 to 0.027 (t -1.3). Flags that apply to a few
percent of stocks give the trees little to learn from and more to overfit, so
they stay warnings for a person to read, not model inputs. A warning is a reason
to open the filing, not a sell signal.

## Short interest (FINRA)

Twice a month every broker reports the shares its customers and its own accounts
are short in each security, as of the 15th and the month end. FINRA adds the
reports up and publishes one figure per security seven business days later. The
files are free, need no account, and go back to 29 December 2017: one per
settlement date, 214 so far, in the lake table `short_interest`.

```
cg short --update        # fetch the settlement dates not yet held (cg update does this too)
cg short AAPL GME        # what is held, and the latest figures for these symbols
```

- **Matching.** A file names each security by the symbol it traded under that
  day and nothing else. Research matches symbols to tickers through Sharadar's
  record of ticker changes (FB before June 2022 is META) and share classes (BRKB
  is BRK.B): 99.9% of the stocks the models rank get a figure.
- **Timing.** A figure counts from the eighth trading day after its settlement
  date, the day after FINRA publishes it, and for 45 days.
- **Signals.** Shares short over shares outstanding on the settlement date, days
  to cover (shares short over average daily volume), and the change in the first
  over three months.

What it shows, over the 106 months there are (2018 to 2026): heavily shorted
stocks do rank lower on the next month's return (mean IC -0.037, t -3.0), but the
return gap is small and unreliable (the most shorted fifth trailed the average
ranked stock by 0.7% a year, t -0.2): a few of them soar. And the models already
know. The short ratio moves with turnover, volatility and size (rank
correlations 0.68, 0.50 and -0.35), half of the most shorted tenth sit in the
model's worst fifth, and against stocks the model scored alike they did no worse
(+0.1% a year). Added to XGBoost the three signals lowered its mean IC from 0.047
to 0.042 (t -0.9). Nine years is a short test, so the table keeps filling and the
signals stay on trial.

## Portfolio construction

A strategy's picks become a portfolio through settings every strategy carries.
The backtester, the screener, trade lists and forward tracking share one step
(`research/construction.py`), so they always agree.

- **`weighting`**: `equal`, or `inverse_vol` to size each position by 1 / its
  volatility over the past 3 months, so each carries similar risk.
- **`max_weight`**: a cap on any one position. What it gives up goes to the
  others, or to T-bills once every position is at the cap.
- **`vol_target`**: when the portfolio's recent volatility is above the target,
  every position is scaled down and the rest held in T-bills (BIL), which earn
  interest in backtests. It never borrows to scale up.
- **`max_sector`** (stock strategies): the most names one sector may supply;
  the next best-ranked stocks from other sectors take the places.
- **`avoid_model`** (stock-factors): a veto. The models are better at spotting
  stocks to avoid than at picking winners, so this drops any stock the chosen
  model ranks in its worst fifth before picking. Backtests then start when the
  model's walk-forward predictions do.

A fourth strategy, **`blend`**, holds a core of ETF rotation beside a smaller
sleeve of stocks (`core`, `sleeve`, `sleeve_weight`), each run as it would be
alone. The parts move differently, so the mix is steadier than the sleeve.

Every backtest also reports **trades per rebalance**: the orders to place each
time, counting entries, exits and resizes of over a quarter of a position. With
every trade placed by hand, that matters as much as turnover.

The Portfolio tab shows where the averaged tree model (ml-stocks' default) ranks
each holding and watchlist stock, warns about any in its worst fifth, and lists
their [red flags](#red-flags).

`cg sweep run STRATEGY --preset construction` sweeps these settings; the
Backtest tab's Robustness section offers the same under **Vary**.

## How sure is a result?

A backtest gives one number from one history. Two tools say how much to read
into it.

**Ranges on every backtest.** Each run reshuffles its daily returns 2,000 times
in blocks of about a month (the stationary bootstrap, which keeps volatility
clustering), holding each day's strategy, SPY and T-bill returns together. That
gives a 95% range for CAGR, Sharpe ratio, max drawdown and the gaps to SPY, and
the share of reshuffled histories in which the strategy beat SPY: a dependable
edge manages 95% or more. Alongside is the alpha left after allowing for the
strategy's beta, with a t-statistic (Newey-West). Leverage raises return but not
alpha. These show under **How sure is this?** in the Backtest tab, in
`cg backtest`, and in Ask's answers.

**More than known tilts?** That alpha only allows for the market. Much of what
beats the market is a lean towards things long known to pay: small companies,
cheap ones, profitable ones, slow-growing ones, and the past year's winners.
So each backtest also reports the alpha left after its leans towards those five
factors and the market, the leans themselves, and how much of its daily movement
they explain. The factor returns are Kenneth French's, a lake table
(`factor_returns`, daily since 1963) that `cg update` refreshes and `cg factors`
shows; his files run a month or two behind, and the comparison stops where they
do. What only repackages these tilts can be had more cheaply from an index fund.

On full history, to September 2026:

| Strategy | Alpha after the market | t | After all six factors | t | Explained | Largest leans |
|---|---|---|---|---|---|---|
| etf-rotation, five funds, six months | 5.5% | 3.4 | 3.8% | 2.5 | 42% | market 0.36, momentum 0.22, size 0.14 |
| etf-rotation | 5.0% | 2.4 | 3.1% | 1.6 | 42% | market 0.41, momentum 0.32, size 0.15 |
| blend | 3.9% | 2.4 | 2.0% | 1.5 | 74% | market 0.57, size 0.40, momentum 0.23 |
| ml-stocks (five models averaged) | 4.5% | 1.5 | 3.3% | 1.2 | 70% | market 1.09, size 0.53 |
| ml-stocks (five averaged), 100 stocks | 3.4% | 1.5 | 1.8% | 0.9 | 83% | market 1.04, size 0.56, profitability 0.21 |
| ml-stocks (one model, xgb) | 4.6% | 1.5 | 3.5% | 1.2 | 70% | market 1.09, size 0.52 |
| ml-stocks (xgb), 100 stocks | 3.1% | 1.3 | 1.5% | 0.7 | 83% | market 1.05, size 0.55, profitability 0.22 |
| ml-stocks (ridge) | 0.6% | 0.3 | -2.3% | -1.2 | 79% | market 0.90, size 0.64, profitability 0.29 |
| stock-factors | 0.3% | 0.1 | -4.0% | -1.7 | 76% | market 1.10, size 0.93, profitability 0.31 |

The rotation keeps most of its edge: about a third was a lean towards momentum,
and what is left of the five-fund variant is still distinguishable from
nothing. The stock portfolios keep none that is. They are small-company,
profitable-company portfolios with a market beta near 1.1, and stock-factors
earns less than those tilts would, after its trading costs. Two cautions: the
factors are paper portfolios that pay no costs, and they describe stocks, not
the bonds, gold and commodities the rotation also holds (hence 42%).

**Sweeps.** One backtest's settings were chosen by someone who had seen the
history. A sweep runs the whole neighbourhood of settings and shows:

- where the variants sit against SPY, and where the default ranks among them: a
  sound strategy does about as well with 30 stocks as with 20;
- which settings matter (the median result for each value of each setting);
- whether the best variant is more than luck. The best of hundreds always looks
  good, so each variant's alpha is compared with the best that luck alone
  produces across the whole sweep, in reshuffles that keep the variants
  together because they are highly correlated. `p alone` is what a variant
  would score as the only try; `p of many` allows for the number tried.

```
cg sweep run stock-factors                      # the standard grid: 336 variants
cg sweep run blend --preset construction        # veto, limits, sizing, volatility target
cg sweep run etf-rotation --preset rates        # what Treasury yields add
cg sweep run etf-rotation --preset macro        # what the credit and jobs filters add
cg sweep run etf-rotation --grid top_n 1 2 3 --grid cash_filter true false
cg sweep list
cg sweep show ID
```

The Backtest tab's **Robustness** section starts a strategy's standard sweep on
the server and shows saved ones. Variants run in parallel processes that
memory-map one copy of the price panels, so a few hundred take a minute or two
on haruhi. Sweeps are saved in `data/sweeps/`.

What a sweep can't do: allow for choices made outside its grid, such as which
factors exist at all, or the strategies tried and dropped before it. The Track
record is the only test free of those.

## Machine learning

A third strategy, **`ml-stocks`**, holds the top 20 stocks as ranked by a model
trained to predict each stock's return over the next month. It uses stock-factors'
default universe and the same keep-rank rule, and works everywhere the other
strategies do: Screener, Backtest, trade lists and Ask.

- **Inputs:** 21 factors per stock and month, from data public at that close:
  momentum (12-1, 6-1), last month's return, distance from the 52-week high,
  volatility, beta, largest daily move, size, dollar volume, turnover, five value
  ratios, four quality ratios, and revenue and asset growth. The models see each
  factor as its percentile among that month's stocks.
- **Models:** gradient-boosted trees (XGBoost), five of them averaged
  (`model=xgb_avg`, the default) or the first of the five alone (`model=xgb`);
  a ridge regression (`model=ridge`), the baseline the trees have to beat; and
  trees taught to rank returns over the next three months, not one
  (`model=xgb_3m`). Their settings are fixed and conservative; with a few years
  of months, tuning would mostly fit noise. [Why five](#why-five-models) is
  below.
- **Walk-forward:** each month is predicted by a model trained from scratch on
  the months whose returns were complete by that day, after at least 24 of them.
  The month just before is always left out, since its return finishes the day
  after the signal. Backtests replay these predictions, so they start once two
  years of history were available. A final model trained on every complete month
  scores later dates, such as the screener's latest close. Tests check that
  rewriting the future changes no earlier prediction. The three-month model
  leaves out the three months before, for the same reason.
- **Rebalancing:** monthly, or `rebalance=quarterly` for a quarter of the
  rebalances.

**Candidate signals.** A new group of inputs starts on trial
(`features.CANDIDATES`). Every training run builds it, trains the single tree
model once more with it added, and reports the month-by-month difference in ranking
skill (`What the ... signals would add`), but the models that rank stocks don't
use it until it has shown it helps. The three-month model gets the same test
against three-month returns, a fairer one for signals that play out slowly. Seven
groups are on trial; none has earned its place:

| Group | What it is | XGBoost's mean IC with it | Without | Months | t of the gain | t for the three-month model |
|---|---|---|---|---|---|---|
| Insider | Insiders' open-market buying and selling | 0.030 | 0.033 | 220 | -0.6 | -0.6 |
| Filings | How much the annual report and its risk factors were rewritten | 0.032 | 0.034 | 247 | -0.9 | -1.1 |
| Earnings | The move around the latest results announcement; the change in quarterly earnings on a year earlier | 0.040 | 0.042 | 310 | -1.9 | -1.8 |
| Issuance | Growth in shares outstanding over one and three years, splits taken out | 0.042 | 0.042 | 310 | 0.4 | 0.8 |
| Flags | Red-flag disclosures in the past year ([Red flags](#red-flags)) | 0.027 | 0.035 | 255 | -1.3 | -0.2 |
| Short | Short interest from FINRA ([Short interest](#short-interest-finra)) | 0.042 | 0.047 | 106 | -0.9 | -0.9 |
| Customers | The named large customers' latest month, weighted by their shares of revenue; the share they bring in ([Who sells to whom](#how-things-are-connected)) | not yet trained with | | | | |

Issuance shows why the test is "what does it add" and not "does it work". Ranked
by it alone, the stocks that issued the most shares lagged those that bought the
most back by 8% a year since 1999 (mean IC -0.030, t -4.5, as strong after 2016 as
before): as good as the best single input the models have. But the models
already see most of it through asset growth, earnings yield and volatility, the
company that prints shares being usually the one that loses money and grows its
balance sheet. Added to them it lifts the mean IC by less than 0.001, which is
not distinguishable from nothing. The reaction to results has carried no signal
on its own in this universe of larger, liquid stocks since 2004 (mean IC 0.002).
The filings signals are the opposite of issuance: unrelated to the other inputs,
but weak alone (mean IC about 0.01), so there is little for the models to gain
([Company filings](#company-filings) has the study).

**One month or three?** A holding period of weeks to months is closer to three
months than one, so the third model learns three-month returns. It does not
rank better. On the months both models ranked, its mean IC against three-month
returns is 0.057 and the one-month model's is 0.057; against one-month returns
it is 0.038 to 0.040 (t of the difference -1.1). What it does do is change its
mind more slowly: held as 20 stocks and rebalanced monthly it makes about 160
trades a year, against 230. Quarterly rebalancing roughly halves either model's
trading (to about 100 and 80 trades a year), at a price: averaged over the
three ways to place the quarters, the one-month model gave up 3 points of return
a year with 20 stocks and 1.6 with 100, the three-month model under 1. The three
placements differ from each other by up to 4 points a year, which says how
little one backtest of these portfolios pins down.

Train on friday's GPU and install the models on haruhi, from PowerShell on the
dev machine, about once a month once a new month's returns are in:

```
python scripts/deploy.py haruhi friday    # the same code on both
python scripts/ml.py train                # friday mirrors, trains; models go to haruhi
```

`cg ml train` trains wherever it's run. On full history the retrain takes
nearly an hour and a half on friday's GPU: one walk-forward is some 310
trainings and four to five minutes, and there are nineteen of them (the five
averaged models, the single model and the three-month model, and twelve
with-and-without tests of the candidate signals). `cg ml status` shows how each
model ranked out of sample next to the stock-factors score: the mean IC (rank
correlation with next month's return), how often it was positive, and the best
fifth's return less the worst fifth's. It also says how far the retraining
moved each model's picks from the training before: how many of its top 20 and
top 100 are the same names at a typical month end, or "unchanged" when the data
was the same. Models live in `data/ml/`.

On full history the walk-forward gives about 310 out-of-sample months, from
2001. As trained on 2026-12-02: the trees' scores had a mean IC of 0.042
(t-statistic 6.2), one model or five averaged, ridge 0.035 and the untrained
stock-factors score 0.030, and the skill showed in every sub-period, weakest in
2008-2019. Most of it is in spotting stocks to avoid: the worst-scored fifth
returned about 0% a year, the other four fifths 7-13%. A 20-stock portfolio
captures little of that. `cg ml status` has the current figures.

### Why five models

One tree model's 20-stock backtest is not steady. Trained a day apart, on data
the vendor had revised slightly in between, the same code gave 9.9% a year and
then 13.4% (SPY 8.6%), with 14 or 15 of the 20 names in common at a typical
rebalance; the drawdown was over 70% both times. Ridge's picks barely moved
(19.9 of 20 names, 8.6% and 8.5%), and 100 stocks from the trees were steady
too (12.6% and 12.5%). The picks at the very top of a tree model's ranking turn
on small differences.

They turn as easily on nothing at all. Each tree model draws at random which
stock-months and inputs each of its trees sees. Ten models that differ only in
those draws ranked equally well (mean IC 0.041 to 0.042), and as 20 stocks
returned anywhere from 12.7% to 15.4% a year before costs. Much of the gap
between two backtests of one model is the luck of the draw.

Averaging several models' predictions takes out part of that luck. On the full
walk-forward, the names in common at a typical month end (20 stocks kept to
rank 40, 100 kept to rank 200):

| | One model | Average of 2 | Of 3 | Of 5 |
|---|---|---|---|---|
| Top 20, two trainings with different draws | 14.2 | 15.6 | 16.5 | 17.1 |
| Top 100, the same | 80.7 | 85.8 | 88.3 | 90.5 |
| Top 20, before and after a small revision to the data | 15.3 | 16.3 | 16.7 | 17.0 |
| Top 100, the same | 84.7 | 87.8 | 89.2 | 90.9 |

The revision is made up: a little noise added to every input, sized so that
ridge's picks moved as far as they really had between the two days. It moved
one tree model's picks about as far as the real one did.

So a revision that costs one model nearly 5 of its 20 names costs the average
of five 3, and each further model buys less while adding over four minutes to
the retrain. Averaging does not rank better: the mean IC is 0.042 either way (t
of the difference 0.9). After costs the 20-stock portfolio returned 13.5% a
year against the single model's 13.4%, and 100 stocks 12.9% against 12.5%, with
slightly fewer trades (about 220 a year against 230) and a drawdown nearly as
deep (66% against 71%). Nor does it settle the return: two different averages
of five gave 14.8% and 13.9% before costs. What it buys is a list that next
month's retraining is less likely to reshuffle.

Averaging the trees with ridge would steady the picks further (18.3 of 20 kept
through the revision) but gives up what the trees add: 10.2% a year before
costs against 14.8%. That was tried and dropped.

Read any 20-stock figure here as good to a couple of points a year at best, and
prefer the 100-stock or blended versions for anything that has to be believed.

## Track record

Backtests can end up fitted, knowingly or not, to the history they're tested on.
The **Track record** tab can't: at each month end, once the next trading day's
close is in, the scheduler records what every tracked strategy would buy, and
the record is never recomputed. Later code, models or data can't change it.

- Tracked from the start: `stock-factors`, `etf-rotation`, and `ml-stocks` under
  the averaged trees, one tree model and ridge. Track another strategy or
  parameter set from the tab (it takes the sidebar's current choice) or with
  `cg track add NAME STRATEGY --set ...`.
- Returns replay the recorded weights through the backtester's own simulation:
  bought at the close after the month end, drifting with prices, after costs.
  A test checks that two recorded months replay exactly as the backtester runs
  them. A ticker renamed after it was picked keeps its prices.
- Forward IC is how well each month's whole ranking ordered the returns that
  followed: the same measure `cg ml status` reports, but out of sample by
  construction.
- A month is recorded only within 3 trading days of its trade date; any later
  and its returns would already be known, so a missed month is skipped and the
  track simply holds on.

The Portfolio tab's trade list shows a "rebalance due" note for the first days
of each month, until a plan is saved from the month-end close or later.

```
cg track list            # every track against SPY
cg track show NAME       # its months and latest picks
cg track record          # record the latest month end now, as the scheduler does
cg track stop NAME       # stop recording; the record stays
```

Records live in `data/track.db`. Ask can read them too.

## Portfolio

The web UI's **Portfolio** tab, per account:

- **Broker sync** (Webull): every morning after the data update, the server
  fetches each Webull stock account's holdings, cash and recent filled orders
  through Webull's official API, records the holdings as that day's snapshot
  and the orders as trades. Accounts appear on their own after the first sync.
  Set `WEBULL_APP_KEY` and `WEBULL_APP_SECRET` in `.env`; the key can trade,
  but crispyguide only reads. Webull also asks you to approve API access in its
  app (Menu > Messages > OpenAPI Notifications): use **Approve access and
  sync** under Import, or `cg portfolio webull-auth`. The approval lapses after
  15 days without any request, which the daily sync prevents. Other brokers
  can be added as a connector in `src/crispyguide/portfolio/brokers/`.
- **Import**, for accounts without a sync: Webull orders exports, and holdings snapshots. In Webull, open
  Account, then Orders, and export; Webull emails `Webull_Orders_Records.csv`.
  Filled stock and ETF orders are imported, and re-importing an overlapping
  export adds only new trades. Webull has no positions export, and order exports
  may cover only recent months, so holdings are anchored by a **snapshot**:
  what the account held at the close of a date, typed in or loaded from a CSV
  with symbol, quantity and cost columns. Holdings are the latest snapshot plus
  the trades after it; record a new snapshot whenever they drift.
- **Holdings**: valued at the latest close, with average cost and profit.
  Splits and ticker changes since a snapshot or trade are applied from
  Sharadar's corporate actions.
- **Performance and risk**: the daily return of what the account held against
  SPY (deposits and withdrawals don't count as gains), beta, expected
  volatility, sector weights, the most correlated holdings, and where the
  stocks held rank on momentum, value and quality.
- **Trade list**: orders in whole shares that move the account to the sidebar
  strategy's targets at the latest close. The strategy only manages what it
  could hold, so an index fund next to the stock strategy is left alone, and
  the hold buffer applies to your real positions. Save a list as a **plan**.
- **Journal**: each plan against the trades imported afterwards: done, partly
  done, not done, or traded without a plan, with slippage against the planned
  price.
- **Watchlists**: symbols with prices and 1, 3 and 12-month returns.

The same from the command line:

```
cg portfolio webull-auth                 # approve API access in the Webull app (once)
cg portfolio sync                        # what the daily scheduler runs
cg portfolio add-account "Webull individual"
cg portfolio snapshot holdings.csv --account "Webull individual" --as-of 2026-11-30
cg portfolio import-webull Webull_Orders_Records.csv --account "Webull individual"
cg portfolio holdings --account "Webull individual"
cg portfolio trade-list stock-factors --account "Webull individual" --cash 5000 --save
```

Everything is kept in `data/portfolio.db` (SQLite) on haruhi. Unlike the lake
and the backtest runs, it can't be downloaded or recomputed, so include it in
backups. Set `CG_WEB_PASSWORD` in `.env` to put a password on the web UI.

## Ask

The **Ask** tab (and `cg ask "..."`) answers questions in plain English:
"which sector ETF has the best 6-month return?", "backtest the ETF rotation on
sector funds since 2023", "how concentrated is my account?". Claude Opus 5.5
runs the conversation through Anthropic's Managed Agents; every tool it can
call runs here, on the server, and only reads:

| Tool | What it does |
|---|---|
| `describe_tables`, `run_sql` | Look up columns; run one SELECT on the sandboxed lake (row cap, 30 s limit) |
| `list_strategies`, `screen`, `backtest`, `list_backtests` | The research code; backtests are saved like any other run |
| `market` | The [observatory](#observatory)'s gauges: every reading against its own history, what is furthest from normal, and what followed readings like today's |
| `connections`, `scan` | Which stocks move together and what each responds to; what the machine's own search found, and how much of it chance would |
| `report_phrase`, `report_themes` | How many companies' annual reports use a phrase, by year and sector; which newly written risks are spreading |
| `list_measures`, `study`, `findings` | What followed when stocks met a condition, and the findings recorded. A study is counted as a look |
| `holdings`, `portfolio_risk`, `trade_list` | The portfolio code; a trade list is a calculation, never saved or traded |

Each answer shows the SQL and tables behind it, the conversation's cost so far
and a link to its trace in the Claude Console. The agent has no built-in tools
and its container has no network access. Each conversation has a hard spending
cap (`CG_ASK_BUDGET_USD`, default $2). Questions, and what the tools return to
Claude, including holdings when asked about the portfolio, are sent to
Anthropic, which keeps each session's history until it is deleted.

The tab has three parts:

- **Conversation**: ask, follow up, and star a question (☆) to keep it.
- **Favorites**: saved questions, each with **Ask now** to ask it again in a
  fresh conversation against the latest data, its last answer, and a title.
  Under **Edit**, **Ask automatically** has the morning scheduler ask it every
  trading day, on one weekday, or on the first trading day of each month.
- **History**: every question with its full answer (text, SQL and tables) and
  what it cost, searchable; ask any of them again, save it as a favourite, or
  carry its conversation on.

A scheduled favourite is asked after the morning update, but only once there's
a close it hasn't been answered from: on a market holiday, or when the update
fails, it waits for the next new close instead of answering from stale data. A
day the scheduler wasn't running is skipped, not caught up. Each scheduled
answer is a fresh conversation under the same cap, costs what asking by hand
would, and appears in Favorites and History marked as scheduled.

History and favourites live in `data/ask/ask.db` (owner-only). From the command
line: `cg ask --history`, `cg ask --favorites`, `cg ask --favorite ID` to ask one
again, `--save` to keep the question being asked, `cg ask --schedule ID WHEN`
(`daily`, a weekday such as `monday`, `monthly`, or `off`), and `cg ask --run-due`
to ask whatever is due now, as the scheduler would.

Set `ANTHROPIC_API_KEY` in `.env`. The agent is created on first use and
updated in place whenever its instructions or tools change in
`src/crispyguide/ask/`; `cg ask --setup` does it on demand.

## Commands

| Command | What it does |
|---|---|
| `cg status` | Show tables, row counts, and last sync |
| `cg update` | Reload tables Sharadar has republished, the Treasury's yields, the FRED series, French's factor returns and FINRA's short interest, then validate |
| `cg factors [--update]` | The standard factor returns, from Kenneth French's data library |
| `cg short [--update] [SYMBOLS]` | Short interest from FINRA: what is held, and the latest figures |
| `cg flags show [TICKERS]` / `cg flags study` | Red flags in force now; did flagged stocks go on to lag? |
| `cg rates [--update] [--days N]` | The latest Treasury yield curve |
| `cg macro [--update]` | The latest of each FRED series (needs `FRED_API_KEY` to update) |
| `cg backfill` | Reload everything; run this after changing `SHARADAR_YEARS` |
| `cg validate` | Run the data health checks |
| `cg schedule --at HH:MM` | Daily: `update`, broker sync, track record, the observatory's panel, gauges and connections, scheduled favourites. Monthly: the scan, and `cg filings refresh` |
| `cg sample` | Load the free sample |
| `cg serve-lake` / `cg mirror URL` | Share the lake with workers |
| `cg market` / `show NAME [--sector S]` / `list` | Gauges of what is changing, each against its own history; what followed readings like today's |
| `cg links` / `show TICKER` / `driver NAME` | Which stocks move together, and what each responds to |
| `cg scan [--run] [--all]` | The machine's own search for relations, set against what chance finds |
| `cg study run "CONDITION"` / `measures` / `refresh` | What followed when stocks met a condition, against those that didn't |
| `cg findings` / `show NAME` / `looks` / `drop NAME` | The findings recorded, and how each has done since it was found |
| `cg strategies` | List strategies and their parameters |
| `cg screen NAME` | Rank the universe on the latest close |
| `cg backtest NAME [--start] [--end] [--set name=value]` | Backtest a strategy and save the run |
| `cg runs` | List saved backtests |
| `cg sweep run` / `list` / `show` | Run a strategy under many settings; is it robust, and more than luck? |
| `cg ml train` / `cg ml status` | Train the ml-stocks models; show how they ranked |
| `cg track list` / `record` / `show` / `add` / `stop` | Forward tracking of strategies |
| `cg filings status` / `fetch` / `measure` / `embed` / `study` | Annual reports from the SEC: how their wording changes, and whether it matters |
| `cg filings index` / `phrase "TEXT"` / `themes` / `theme N` / `kinship [TICKER]` | What the reports say: a phrase over the years, risks that are spreading, who reads alike and who names whom |
| `cg company TICKER` | One company: who it is, how the stock has done, ten years of results, its valuation against its own history and today's market, what the price assumes, against its peers, what the signals say of it, what its reports newly say, and whom it is connected to |
| `cg filings customers [TICKER] [--build]` | Who sells to whom: the large customers reports name, their shares of revenue over the years, and the suppliers that depend on a company |
| `cg filings quarterly [--fetch] [--build]` | Quarterly reports: fetch and read them, and the risks they add mid-year (`phrase --quarterly`, `themes --quarterly`) |
| `cg filings refresh` | Every filings step, start to finish (the scheduler runs it monthly) |
| `cg portfolio ACTION` | Accounts, snapshots, Webull imports, holdings, trade lists |
| `cg ask "QUESTION" [--continue SESSION]` | Ask in plain English (needs `ANTHROPIC_API_KEY`) |
| `cg web` | Start the web interface |
| `cg jupyter` | Start JupyterLab (needs `JUPYTER_TOKEN`) |

## Upgrading the history tier

Change the plan at Sharadar, set `SHARADAR_YEARS` to `10` or `full`, restart the
services (the scheduler reads `.env` when it starts; otherwise its next daily
update reloads the old tier), and run `cg backfill`. Then retrain the models with
`python scripts/ml.py train`. The lake is on full history: about 2.5 GB, loaded
in a couple of minutes.

## Data notes

- In `fundamentals`, use the as-reported dimensions (`ARQ`, `ARY`, `ART`) for
  backtests. Their `date` column is the filing date, so filtering on it avoids
  lookahead. The `MR*` dimensions include later restatements.
- `closeadj` is adjusted for splits, dividends and spinoffs; `close` for splits only.
- `daily.marketcap` and `daily.ev` are in millions of USD.
- Full history: stock and SPY prices from 1997-12-31, `daily` from 1998-12,
  fundamentals from the 1990s. BIL starts 2007-05-30; most other ETFs in
  2000-2007.
- `rates` is in percent a year, from 1990. Not every maturity has every day:
  the 1-month starts in August 2001, the 30-year is missing from 2002 to 2006,
  and the 6-week, 2-month and 4-month are recent. The `funds` table has BIL only
  from its launch; the modelled history before it exists in backtests, not in
  the table.
- `macro` has several rows for one figure when it was revised. Filter on
  `known_until IS NULL` for today's values, or on a day between `known_from` and
  `known_until` for what was known then.
- `factor_returns` is in decimal returns a day and ends a month or two ago. It is
  copyright Eugene F. Fama and Kenneth R. French: kept for personal research.
- `short_interest` names a security by its symbol on the settlement date, with no
  dot for a share class (`BRKB`), so join it to prices through
  `Dataset.short_interest()`, not on `symbol = ticker`. A figure wasn't public
  until seven business days after `settlement`.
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

This copies the committed `HEAD` to `~/crispyguide` on the target (inside WSL
on friday) and installs it; on haruhi it also restarts the services. It needs SSH
key access and git on the target, and uses the `friday` and `haruhi` host
aliases in `~/.ssh/config`. Run it from PowerShell, not Git Bash, so it can use
the Windows SSH agent. Each target keeps its own `.env`, which is never copied.
