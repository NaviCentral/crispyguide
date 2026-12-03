"""Who sells to whom: the customers annual reports name, and their shares of revenue.
The sentences are as real reports write them."""

import pandas as pd
import pytest

from crispyguide.filings import customers, text

T = pd.Timestamp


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
