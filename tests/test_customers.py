"""Who sells to whom: the customers annual reports name, and their shares of revenue.
The sentences are as real reports write them."""

import json

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake
from test_filings import CONTACT, FakeSec, Reply, submissions

from crispyguide import cli
from crispyguide.filings import corpus, customers, edgar, kinship, text, trends
from crispyguide.ml import features
from crispyguide.research.data import Dataset

T = pd.Timestamp
FILED = {2019: "2020-02-14", 2020: "2021-02-12"}  # each fiscal year's report


def directory() -> customers.Directory:
    """A few companies, as the lake and the SEC's lists know them."""
    rows = [  # cik, ticker, name today, earlier names, listed from, until
        (104169, "WMT", "WALMART INC", ["WAL MART STORES INC"], "1980-01-01", None),
        (37996, "F", "FORD MOTOR CO", [], "1980-01-01", None),
        (1467858, "GM", "GENERAL MOTORS CO", [], "2010-11-18", None),
        (320193, "AAPL", "APPLE INC", [], "1980-12-12", None),
        (1418121, "APLE", "APPLE HOSPITALITY REIT INC", [], "2015-05-18", None),
        (354950, "HD", "HOME DEPOT INC", [], "1981-09-22", None),
        (60667, "LOW", "LOWES COMPANIES INC", [], "1980-01-01", None),
        (826083, "DELL1", "DELL INC", [], "1988-06-22", "2013-10-29"),
        (1571996, "DELL", "DELL TECHNOLOGIES INC", [], "2016-09-07", None),
        (909832, "COST", "COSTCO WHOLESALE CORP", [], "1985-12-05", None),
        (27419, "TGT", "TARGET CORP", ["DAYTON HUDSON CORP"], "1980-01-01", None),
        (1018724, "AMZN", "AMAZON COM INC", [], "1997-05-15", None),
        (21344, "KO", "COCA COLA CO", [], "1980-01-01", None),
        (200406, "JNJ", "JOHNSON & JOHNSON", [], "1980-01-01", None),
        (47217, "HPQ", "HP INC", ["HEWLETT PACKARD CO"], "1980-01-01", None),
        (1645590, "HPE", "HEWLETT PACKARD ENTERPRISE CO", [], "2015-11-02", None),
        (1090012, "DVN", "DEVON ENERGY CORP", [], "1988-09-29", None),
        (1000, "MAT", "MATTEL INC", [], "1980-01-01", None),
        (1281761, "RF", "REGIONS FINANCIAL CORP", [], "2004-07-01", None),
    ]
    universe = pd.DataFrame([(c, t, n) for c, t, n, *_ in rows], columns=["cik", "ticker", "name"])
    filed = pd.DataFrame([(c, e) for c, _, _, earlier, *_ in rows for e in earlier],
                         columns=["cik", "name"])
    # Others on record: a second Home company, so "Home" alone is no one's.
    everyone = pd.concat([universe[["cik", "name"]], pd.DataFrame(
        {"cik": [1, 2], "name": ["HOME BANCSHARES INC", "GENERAL MILLS INC"]})])
    spans = pd.DataFrame([(c, T(a), T(b) if b else None) for c, _, _, _, a, b in rows],
                         columns=["cik", "first", "last"])
    return customers.make_directory(universe, filed, everyone, spans)


NAMES = directory()


def named(sentence: str, filed: str = "2026-02-15", own=(), local=None) -> list[str]:
    found = NAMES.find(sentence, T(filed), frozenset(own), local)
    return [NAMES.tickers[cik] for _, _, cik in found]


def shares(sentence: str, filed: str = "2026-02-15") -> dict[str, float | None]:
    found = NAMES.find(sentence, T(filed))
    return {NAMES.tickers[c]: v for c, v in customers.shares(sentence, found).items()}


def test_a_report_is_cut_into_sentences_but_not_after_inc_or_an_initial():
    line = ('Apple Inc. ("Apple") accounted for 50% of total revenue. Samsung accounted '
            'for 10%; the U.S. Government accounted for 5%. No other customer did.')
    assert customers.sentences(line) == [
        'Apple Inc. ("Apple") accounted for 50% of total revenue.',
        "Samsung accounted for 10%; the U.S. Government accounted for 5%.",
        "No other customer did."]
    assert customers.sentences("Ford took 12%; Target took 9%.") == [
        "Ford took 12%;", "Target took 9%."]


def test_the_sentences_kept_are_those_that_may_name_a_customer_or_a_supplier():
    report = "\n".join([
        "Item 1. Business",
        "Our largest customer, Walmart Inc., accounted for 16% of our net sales in 2025. "
        "We have 5,000 employees.",
        "Net sales increased 8% in 2025.",  # no customer
        "Revenues from each customer that were 10% or greater of total revenues were as "
        "follows:", "Apple Inc.", "23 %", "Samsung", "12 %",
        "We purchase substantially all of our wafers from Taiwan Semiconductor.",
        "We depend on our suppliers for components.",  # names no one
    ])
    found = customers.candidates(report)
    assert found["customers"] == [
        "Our largest customer, Walmart Inc., accounted for 16% of our net sales in 2025.",
        "Revenues from each customer that were 10% or greater of total revenues were as "
        "follows: Apple Inc. 23 % Samsung 12 % We purchase substantially all of our wafers "
        "from Taiwan Semiconductor. We depend on our suppliers for components."]
    assert found["suppliers"] == [
        "We purchase substantially all of our wafers from Taiwan Semiconductor."]


def test_the_description_of_the_business_is_found_past_the_table_of_contents():
    body = "We make widgets for retailers. " * 80
    plain = "\n".join(["Item 1. Business 3", "Item 1A. Risk Factors 9", "Item 1. Business",
                       body, "Item 1A. Risk Factors", "Things could go wrong. " * 80,
                       "Item 2. Properties", "We lease an office."])
    found = text.business(plain)
    assert found.startswith("Item 1. Business\nWe make widgets") and found.count("widgets") == 80
    assert "Risk" not in found
    assert text.business("Item 1. Business 3\nItem 1A. Risk Factors 9") == ""
    assert set(text.sections(plain)) == {"risk", "mdna"}


def test_a_company_is_found_under_every_name_it_has_used():
    assert named("Sales to Wal-Mart Stores, Inc. accounted for 26% of net sales.",
                 "2012-03-01") == ["WMT"]
    assert named("Walmart accounted for approximately 15% of net sales.") == ["WMT"]
    assert named("Walmart's share of our net sales was 15%.") == ["WMT"]
    assert named("The Home Depot and Lowe's accounted for 20% and 18% of net sales.") == [
        "HD", "LOW"]
    assert named("Amazon.com, Inc. and The Coca-Cola Company each accounted for 11% of "
                 "revenue.") == ["AMZN", "KO"]
    assert named("Sales to Johnson & Johnson represented 12% of revenue.") == ["JNJ"]
    assert named("Sales to Dayton Hudson Corporation were 14% of net sales.",
                 "2000-03-01") == ["TGT"]
    # The longest name that fits: the hotel company is not Apple.
    assert named("Apple Hospitality REIT and Apple each accounted for 10% of revenue.") == [
        "APLE", "AAPL"]
    # By its first word, where no other listed company's name begins with it.
    assert named("Costco accounted for 11% of net sales.") == ["COST"]
    assert named("Ford accounted for 12% of our net sales.") == ["F"]
    assert named("Home accounted for 5% of revenue.") == []  # Home Depot or Home Bancshares
    assert named("General accounted for 5% of revenue.") == []
    # Short names count written in capitals; ordinary words never do.
    assert named("HP accounted for 15% of net revenue.") == ["HPQ"]
    assert named("Hp accounted for 15% of net revenue.") == []
    assert named("Sales to customers in North America accounted for 60% of revenue.") == []


def test_a_name_two_companies_have_used_goes_to_the_one_listed_then():
    sentence = "Dell accounted for 12% of net revenue."
    assert named(sentence, "2010-03-01") == ["DELL1"]
    assert named(sentence, "2020-03-01") == ["DELL"]
    assert named("Hewlett-Packard accounted for 14% of revenue.", "2012-03-01") == ["HPQ"]
    assert named("Hewlett Packard Enterprise accounted for 14% of revenue.") == ["HPE"]


def test_not_the_reports_own_company_nor_one_it_bought():
    assert named("Mattel's three largest customers, Walmart and Target, accounted for 42% of "
                 "net sales.", own={1000}) == ["WMT", "TGT"]
    assert named("Revenue attributable to the acquisition of Devon Energy represented 15% of "
                 "total revenue.") == []


def test_not_a_name_inside_a_longer_one_nor_one_whose_products_are_sold():
    assert named("Sales to Coca-Cola European Partners accounted for 10% of net sales.") == []
    assert named("The Coca-Cola Company accounted for 10% of net sales.") == ["KO"]
    assert named("U.S. Regions accounted for 30% of revenue.") == []
    assert named("Sales to Target Stores accounted for 9% of net sales.") == ["TGT"]
    assert named("During 2024, sales of Apple and HP products accounted for approximately 18% "
                 "and 11% of our consolidated net sales, respectively.") == []
    assert named("Driven by strong sales in Costco and Target, our sales rose 6%.") == []
    assert named("Net sales of our products to Walmart were 20% of net sales.") == ["WMT"]
    assert named("HP products represent approximately 8% of our total sales.") == []
    assert named("The agreements require us to pay Walmart a fee of 2% of gross revenues.") == []
    assert named("Sales to Apple 3000 Ltd accounted for 9% of revenue.") == []
    assert named("According to Amazon, hospitals accounted for 9% of pharmaceutical sales.") \
        == []
    assert named("Our primary competitor in pineapples is Walmart; pineapples accounted for 8% "
                 "of revenues.") == []


def test_a_name_that_is_also_a_word_needs_the_report_to_say_it_is_a_name():
    names = directory()
    texts = ["We target markets where the target customer is a regional bank. Target "
             "stores sell our goods. Regions Financial is a lender in many regions."] * 3
    assert names.judge_words(texts) >= {"target", "regions"}
    assert "walmart" not in names.wordy

    def found(sentence, formal=frozenset()):
        return [names.tickers[c] for _, _, c in names.find(sentence, T("2026-02-15"),
                                                           formal=formal)]

    assert found("Target accounted for 9% of net sales.") == []
    # Written out with its legal ending somewhere in the report, or listed with others.
    assert found("Target accounted for 9% of net sales.", formal={"target"}) == ["TGT"]
    assert found("Walmart, Target and Costco accounted for 40% of net sales.") == [
        "WMT", "TGT", "COST"]
    assert found("Regions accounted for 30% of revenue.") == []
    report = {"filed": "2026-02-15", "business": "We sell to Target Corporation.",
              "customers": ["Target accounted for 9% of net sales."]}
    assert [names.tickers[r["customer_cik"]] for r in customers.links_of(names, report)] == [
        "TGT"]


def test_a_company_named_in_full_goes_by_its_first_word_in_the_rest_of_the_report():
    names = customers.make_directory(
        pd.DataFrame({"cik": [37996, 1467858, 320193, 1418121],
                      "ticker": ["F", "GM", "AAPL", "APLE"],
                      "name": ["FORD MOTOR CO", "GENERAL MOTORS CO", "APPLE INC",
                               "APPLE HOSPITALITY REIT INC"]}),
        pd.DataFrame(columns=["cik", "name"]),
        pd.DataFrame({"cik": [9], "name": ["FORD FOUNDATION HOLDINGS"]}),  # "Ford" is two's
        pd.DataFrame(columns=["cik", "first", "last"]))
    sentence = ("In 2014, General Motors and Ford, two of the largest automotive manufacturers, "
                "accounted for 22% and 21% of our net sales, respectively.")
    report = {"filed": "2015-02-10", "business": "", "customers": [sentence]}
    assert {names.tickers[r["customer_cik"]]: r["share"]
            for r in customers.links_of(names, report)} == {"GM": None}
    report["customers"] = ["Ford Motor Company and General Motors Company are our largest "
                           "customers, representing 43% of our sales.", sentence,
                           "Apple Hospitality REIT and Apple accounted for 10% of revenue."]
    assert {names.tickers[r["customer_cik"]]: r["share"]
            for r in customers.links_of(names, report)} == {
        "F": 21.0, "GM": 22.0, "APLE": None, "AAPL": None}


def test_a_report_can_give_a_company_a_short_name_of_its_own():
    business = ('We supply seats to General Motors Company ("GM"), Ford and others. Our '
                'contract with Walmart Inc. and its subsidiaries (“Wally”) runs to 2030.')
    local = NAMES.defined(business, T("2026-02-15"))
    assert local == {"gm": 1467858, "wally": 104169}
    assert named("GM accounted for 22% of our net sales.", local=local) == ["GM"]
    assert named("GM accounted for 22% of our net sales.") == []
    assert named("Wally accounted for 9% of net sales.", local=local) == ["WMT"]


@pytest.mark.parametrize("sentence, expected", [
    # One company, one share.
    ("In 2025, General Motors, one of the largest automotive and light truck manufacturers in "
     "the world, accounted for 22% of our net sales.", {"GM": 22.0}),
    ("Our largest customer, Walmart Inc., represented approximatel y 16% i n 2025 and 2024 and "
     "15% in 2023 of our net sales from continuing operations.", {"WMT": 16.0}),
    # Several years: the latest, which most reports give first.
    ("The Company’s largest customer in 2025, Amazon, accounted for approximately 17%, 15% and "
     "13% of net sales in 2025, 2024 and 2023, respectively.", {"AMZN": 17.0}),
    ("For fiscal years 2026, 2025, and 2024, we had one end customer, Apple Inc., who purchased "
     "through multiple contract manufacturers and represented approximately 91 percent, 89 "
     "percent, and 87 percent, of the Company’s total net sales, respectively.",
     {"AAPL": 91.0}),
    ("In 2023, 2024 and 2025, Costco accounted for 9%, 10% and 12% of net sales.",
     {"COST": 12.0}),
    ("Net sales to the Company’s largest customer, Walmart Stores, Inc. and its affiliates, "
     "were 26%, 27% and 25% of consolidated net sales for the fiscal years ended June 30, "
     "2026, 2025 and 2024, respectively.", {"WMT": 26.0}),
    # Each its own.
    ("In addition, Ford accounted for 12%, Mercedes-Benz and Volkswagen each accounted for "
     "10% and Target accounted for 9% of our 2025 net sales.", {"F": 12.0, "TGT": 9.0}),
    ("During 2025, Amazon.com, Inc. and Wal-Mart, Inc. accounted for approximately 11% and 9%, "
     "respectively, of our consolidated net revenues.", {"AMZN": 11.0, "WMT": 9.0}),
    ("Home Depot and Lowe's each accounted for 14% of net sales.", {"HD": 14.0, "LOW": 14.0}),
    # Theirs together: no share for either.
    ("In 2025, the Company's three largest customers, Walmart, Target, and Amazon, in the aggregate, "
     "accounted for approximately 42% of worldwide consolidated net sales.",
     {"WMT": None, "TGT": None, "AMZN": None}),
    # A threshold is not a share; a share in brackets after one is.
    ("Three customers each account for 10% or more of our net sales: Ford, Costco, and "
     "Target.", {"F": None, "COST": None, "TGT": None}),
    ("Only Wal-Mart Stores, Inc. accounted for ten percent or more (12.1%) of the Company's "
     "annual sales.", {"WMT": 12.1}),
    # A change is not a share.
    ("Sales to Walmart increased 8% and accounted for 26% of net sales.", {"WMT": 26.0}),
    ("Sales to Costco rose by $9.8 million, or 18.4%, to $43.2 million, or 12% of net sales.",
     {"COST": 12.0}),
    ("Revenue from Walmart declined $9.8 million, or 18.4%, to $43.2 million.", {"WMT": None}),
    ("Sales to Walmart grew $5 million, or 7%, decrease in margin aside.", {"WMT": None}),
    # Several shares and only one of the companies ours: whose is whose can't be told.
    ("Saudi Aramco and Exxon Mobil were responsible for 21% and 17%, respectively, of the "
     "Company's revenues.", {}),
    ("Saudi Aramco and Walmart were responsible for 21% and 17%, respectively, of the "
     "Company's revenues.", {"WMT": None}),
    # A share of a group of customers is not the company's.
    ("The Company's sales to Forest River and Target, on a combined basis, accounted for 49% "
     "of net sales.", {"TGT": None}),
    ("Revenue from our two largest customers, Ford and BAE Systems represented 41% of our "
     "revenue.", {"F": None}),
    ("Ford and BAE Systems each represented 12% of our revenue.", {"F": 12.0}),
    # Nor is a share of something else.
    ("Target represented approximately 43% of the Company's total assets and 24% of its "
     "total revenues.", {"TGT": 24.0}),
    ("In 2025, one customer, General Motors, accounted for more than 10% of our consolidated "
     "revenues, and our five largest customers accounted for 80% of our consolidated revenues.",
     {"GM": None}),
    ("Our largest distributor, Walmart, accounted for approximately 15% of our revenue in 2022 "
     "and our top eight distributors, including Walmart, accounted for a total of 34% of our "
     "revenue in 2022.", {"WMT": 15.0}),
    # A company named twice running is one mention.
    ('Walmart Inc. and subsidiaries (“Walmart”), the Company’s second largest customer in 2025, '
     "accounted for approximately 13%, 14% and 15% of net sales in 2025, 2024 and 2023.",
     {"WMT": 13.0}),
])
def test_the_share_of_revenue_goes_to_the_company_the_sentence_gives_it(sentence, expected):
    assert shares(sentence) == expected


def test_one_reports_mentions_of_a_customer_are_one_link():
    report = {"filed": "2026-02-15", "business": 'Our customers include Target Corporation '
              '("Target Stores").',
              "customers": [
                  "Sales to Walmart accounted for 20% of net sales in 2025.",
                  "Walmart accounted for 20% and 21% of net sales in 2025 and 2024.",
                  "Walmart, Target Stores and Costco accounted for 50% of net sales.",
                  "Our largest customer, Walmart, accounted for 21% of net sales."]}
    found = {NAMES.tickers[r["customer_cik"]]: r for r in customers.links_of(NAMES, report)}
    assert set(found) == {"WMT", "TGT", "COST"}
    assert found["WMT"]["share"] == 20.0  # the share given most often
    assert found["WMT"]["sentence"].startswith("Sales to Walmart")
    assert found["TGT"]["share"] is None and found["TGT"]["sentence"].startswith("Walmart, Target")


# ---------------------------------------------------------------- a small corpus


def annual_report(k: int, year: int) -> bytes:
    """S00 names S03 and its share; S01 names S03 and S05 with theirs; S02 names three
    with one share between them; the rest name no one. Each says it twice, as reports
    do: in the description of the business and in the notes."""
    said = {
        0: f"Sales to Stock 3 Inc. accounted for {30 if year == 2019 else 25}% and 22% of our "
           f"net sales in {year} and {year - 1}, respectively.",
        1: "Stock 3 and Stock 5, Inc. accounted for 12% and 11% of revenue, respectively.",
        2: "Our largest customers, Stock 3, Stock 5 and Stock 6, together accounted for 40% "
           "of net sales.",
    }.get(k, "No customer accounted for 10% or more of our net sales.")
    return f"""<html><body><p>Item 1. Business</p>
<p>{"We make parts for other companies. " * 60}</p><p>Customers</p><p>{said}</p>
<p>Item 1A. Risk Factors</p><div>{"Our results may suffer. " * 80}</div>
<p>Item 2. Properties</p><p>We lease an office.</p>
<p>Item 7. Management's Discussion and Analysis</p><div>{"Revenue grew. " * 150}</div>
<p>Item 8. Financial Statements</p><p>Note 12. Customers. {said}</p></body></html>""".encode()


@pytest.fixture(scope="module")
def sold(tmp_path_factory):
    """Ten companies' reports for two years, fetched and measured."""
    tmp = tmp_path_factory.mktemp("customers")
    data = build_lake(tmp / "lake")
    universe = corpus.pilot_universe(data, since=str(DATES[0].date()))
    pages = {}
    for k, company in enumerate(universe.itertuples()):
        filings = []
        for year, filed in FILED.items():
            accession = f"{company.cik:010d}-{year % 100}-000001"
            doc = f"r{year}.htm"
            filings.append((accession, "10-K", filed, f"{year}-12-31", doc))
            url = f"{edgar.ARCHIVES}/{company.cik}/{accession.replace('-', '')}/{doc}"
            pages[url] = Reply(content=annual_report(k, year))
        pages[f"{edgar.SUBMISSIONS}/CIK{company.cik:010d}.json"] = submissions(company.cik,
                                                                                filings)
    root = tmp / "filings"
    corpus.fetch(root, universe, edgar.Edgar(CONTACT, session=FakeSec(pages),
                                             sleep=lambda s: None), since="2019-01-01")
    corpus.measure(root, tmp, workers=1)
    return tmp, root


def test_each_report_is_read_once_and_its_customers_linked(sold):
    tmp, root = sold
    with pytest.raises(ValueError, match="haven't been worked out yet"):
        customers.load(tmp)
    got = customers.gather(root, tmp, workers=1)
    assert (got["reports"], got["read"], got["unreadable"]) == (20, 20, 0)
    assert customers.gather(root, tmp, workers=2)["read"] == 0  # never read twice
    kept = customers.business_texts(tmp, ["0000001000-20-000001", "nothing"])
    assert list(kept) == ["0000001000-20-000001"]
    assert kept["0000001000-20-000001"].startswith("Item 1. Business\nWe make parts")
    # Who names whom reads the description of the business too.
    report = pd.DataFrame({"cik": [1000], "accession": ["0000001000-20-000001"]})
    assert "We make parts" in kinship.originals(root, report, tmp)[0]
    assert "We make parts" not in kinship.originals(root, report)[0]

    built = customers.build(root, tmp, Dataset(tmp / "lake"))
    assert (built["reports"], built["naming"], built["links"], built["with_share"]) == (
        20, 6, 12, 6)
    assert customers.current(tmp)
    held = customers.load(tmp)
    s00 = held.links[held.links["ticker"] == "S00"]
    assert s00["customer"].tolist() == ["S03", "S03"] and s00["share"].tolist() == [30.0, 25.0]
    assert s00["sentence"].iloc[1].startswith("Sales to Stock 3 Inc. accounted for 25%")

    one = customers.one(held, "s00")
    assert one["latest"]["accession"] == "0000001000-20-000001"
    assert one["customers"]["share"].tolist() == [25.0]
    assert one["history"].loc["S03"].tolist() == [30.0, 25.0] and one["years"] == [2020, 2021]
    three = customers.one(held, "S03")
    assert three["customers"].empty
    assert three["named_by"].set_index("ticker")["share"].to_dict() == pytest.approx(
        {"S00": 25.0, "S01": 12.0, "S02": np.nan}, nan_ok=True)
    lines = customers.describe(held, "S00", pd.Series({"S03": "Stock 3"}))
    assert lines[0] == ("S00's annual report filed 2021-02-12 names as large customers: "
                        "S03 (Stock 3), 25%.")
    assert lines[1] == "  S03 over the years: 2020 30%, 2021 25%"
    assert customers.describe(held, "S03")[-1].startswith(
        "Named as a large customer in 3 other companies' latest reports: S00, 25% of its "
        "revenue; S01, 12% of its revenue; S02, share not given")
    assert "names no customer" in customers.describe(held, "S04")[0]
    assert customers.describe(held, "XYZ")[0] == "XYZ has no annual report in the corpus."
    most = customers.most_named(held)
    assert most.iloc[0][["customer", "suppliers", "with_share"]].tolist() == ["S03", 3, 2]
    assert customers.most_dependent(held).iloc[0][["ticker", "customer", "share"]].tolist() \
        == ["S00", "S03", 25.0]


def test_the_links_reach_the_lake_and_the_models_inputs(sold):
    tmp, root = sold
    customers.gather(root, tmp, workers=1)
    customers.build(root, tmp, Dataset(tmp / "lake"))
    data = Dataset(tmp / "lake")
    assert "customer_links" in data.version
    assert data.customer_links([T("2020-01-31")]).empty  # nothing filed yet
    known = data.customer_links([T("2021-03-31")])
    pairs = {(r.ticker, r.customer): r.share for r in known.itertuples()}
    assert pairs == pytest.approx({("S00", "S03"): 25.0, ("S01", "S03"): 12.0,
                                   ("S01", "S05"): 11.0, ("S02", "S03"): np.nan,
                                   ("S02", "S05"): np.nan, ("S02", "S06"): np.nan},
                                  nan_ok=True)

    day = data.calendar[300]  # after the second reports were filed
    frame = features.build(data, [day]).set_index("ticker")
    prices = data.stock_prices_filled()
    i = data.calendar.get_loc(day)
    moved = prices.iloc[i] / prices.iloc[i - features.MONTH] - 1
    assert frame.loc["S00", "cus_return_1m"] == pytest.approx(moved["S03"])
    assert frame.loc["S01", "cus_return_1m"] == pytest.approx(
        (12 * moved["S03"] + 11 * moved["S05"]) / 23)
    assert frame.loc["S02", "cus_return_1m"] == pytest.approx(
        moved[["S03", "S05", "S06"]].mean())
    assert frame.loc["S00", "cus_share"] == pytest.approx(0.25)
    assert frame.loc["S01", "cus_share"] == pytest.approx(0.23)
    assert np.isnan(frame.loc["S02", "cus_share"])  # shares not given
    assert frame.drop(index=["S00", "S01", "S02"])[["cus_return_1m", "cus_share"]] \
        .isna().all().all()
    assert features.GROUPS["customers"] == ("cus_return_1m", "cus_share")
    assert "customers" in features.CANDIDATES
    assert not set(features.GROUPS["customers"]) & set(features.production())


def test_reports_that_cannot_be_read_are_left_for_the_next_run(sold, tmp_path, monkeypatch):
    _, root = sold
    real = customers.read

    def flaky(root, cik, accession):
        if cik >= 1004:
            raise OSError("gone")
        return real(root, cik, accession)

    monkeypatch.setattr(customers, "read", flaky)
    monkeypatch.setattr(trends, "RETRIES", (0, 0))
    with pytest.raises(ValueError, match="12 reports couldn't be read; the 8 read are kept"):
        customers.gather(root, tmp_path, workers=1)
    assert customers.stamp(tmp_path) is None
    monkeypatch.setattr(customers, "read", real)
    again = customers.gather(root, tmp_path, workers=1)
    assert (again["read"], again["reports"]) == (12, 20)
    assert customers.stamp(tmp_path) == {"reports": 20, "build": customers.BUILD}


def test_the_command_line_and_the_connections_tab_show_who_sells_to_whom(
        sold, monkeypatch, capsys):
    tmp, root = sold
    monkeypatch.setenv("CG_DATA_DIR", str(tmp))
    monkeypatch.setenv("CG_FILINGS_DIR", str(root))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    assert cli.main(["filings", "customers", "--build"]) == 0
    out = capsys.readouterr().out
    assert "12 links from 6 of 20 reports: 3 companies naming 3 customers" in out
    assert "S03    Stock 3                             3 companies, typically 18.5% of their" \
        in out
    assert cli.main(["filings", "customers", "S01"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "names as large customers: S03 (Stock 3), 12%; S05 (Stock 5), 11%." in out
    assert "As the latest report puts it: S03: Stock 3 and Stock 5, Inc. accounted" in out
    assert cli.main(["filings", "status"]) == 0
    assert "customers named: 12 links from 6 of 20 reports" in capsys.readouterr().out

    from streamlit.testing.v1 import AppTest

    from test_web import APP

    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("6 name such a customer" in c.value for c in at.caption)
    at.text_input(key="cus.ticker").set_value("S03").run()
    assert not at.exception
    assert any(m.value.startswith("**Named as a large customer in other companies' latest "
                                  "reports** (3)") for m in at.markdown)
    at.text_input(key="cus.ticker").set_value("S00").run()
    assert not at.exception
    specs = [json.loads(chart.proto.spec) for chart in at.get("vega_lite_chart")]
    assert any('"Share of revenue"' in json.dumps(spec) for spec in specs)
