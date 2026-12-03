"""Client for the SEC's EDGAR service: a company's list of filings, and the documents.

EDGAR is free and needs no key, but the SEC's fair-access rules ask every automated
client to identify itself in the User-Agent header with a name and an email
address, and to make no more than 10 requests a second. This client refuses to
start without a contact, and makes 5 a second.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests

SUBMISSIONS = "https://data.sec.gov/submissions"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
QUARTERS = "https://www.sec.gov/Archives/edgar/full-index"  # every filing, a file a quarter
PAUSE = 0.2  # seconds between requests: half the SEC's limit
RETRY_AFTER = (2, 5, 15, 60)  # seconds, when the SEC says slow down or has a hiccup
ANNUAL = ("10-K", "10-K405", "10-KSB", "10-KT")  # annual reports, under their past names
QUARTERLY = ("10-Q",)  # quarterly reports


class EdgarError(RuntimeError):
    pass


@dataclass(frozen=True)
class Filing:
    cik: int
    accession: str  # 0000320193-23-000106
    form: str
    filed: str  # the day it became public, YYYY-MM-DD
    period: str  # the period it reports on
    document: str  # the main document's file name

    @property
    def url(self) -> str:
        folder = self.accession.replace("-", "")
        if self.document:
            return f"{ARCHIVES}/{self.cik}/{folder}/{self.document}"
        return f"{ARCHIVES}/{self.cik}/{self.accession}.txt"  # older filings: one text file


class Edgar:
    def __init__(self, contact: str, session=None, pause: float = PAUSE, sleep=time.sleep,
                 clock=time.monotonic):
        contact = (contact or "").strip()
        if "@" not in contact:
            raise EdgarError(
                "the SEC asks automated clients to identify themselves: set CG_SEC_CONTACT in "
                ".env to a name and an email address, for example \"Jane Doe jane@example.com\"")
        self._session = session or requests.Session()
        self._headers = {"User-Agent": contact, "Accept-Encoding": "gzip, deflate"}
        self._pause, self._sleep, self._clock = pause, sleep, clock
        self._last = None
        self.requests = 0
        self._listings: dict | None = None

    def remembering(self) -> Edgar:
        """Keep each company's list of annual and quarterly reports once asked for, so
        a second question about it (the quarterly fetch after the annual one) costs no
        request. For one run: a list kept is not asked for again."""
        self._listings = {}
        return self

    def _get(self, url: str):
        for wait in (*RETRY_AFTER, None):
            if self._last is not None:
                due = self._last + self._pause - self._clock()
                if due > 0:
                    self._sleep(due)
            self._last = self._clock()
            self.requests += 1
            try:
                resp = self._session.get(url, headers=self._headers, timeout=60)
            except requests.RequestException as exc:
                if wait is None:
                    raise EdgarError(f"GET {url} failed: {type(exc).__name__}") from None
                self._sleep(wait)
                continue
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504) and wait is not None:
                self._sleep(wait)
                continue
            if resp.status_code == 403:
                raise EdgarError(
                    f"the SEC refused {url} (403): it does this to clients it can't identify "
                    "or that ask too fast. Check CG_SEC_CONTACT and try again later.")
            raise EdgarError(f"GET {url} returned {resp.status_code}")
        raise EdgarError(f"GET {url} kept failing")

    def filings(self, cik: int, forms=ANNUAL, since: str | None = None) -> list[Filing]:
        """A company's filings of the given forms, oldest first. Amendments (10-K/A)
        aren't in ANNUAL: they correct a report rather than being the year's report."""
        key = (int(cik), since)
        if self._listings is not None and key in self._listings \
                and set(forms) <= set(ANNUAL + QUARTERLY):
            return sorted((f for f in self._listings[key] if f.form in forms),
                          key=lambda f: (f.filed, f.accession))
        kept = set(forms) | (set(ANNUAL + QUARTERLY) if self._listings is not None else set())
        found = self._list(cik, kept, since)
        if self._listings is not None:
            self._listings[key] = found
        return sorted((f for f in found if f.form in forms), key=lambda f: (f.filed, f.accession))

    def _list(self, cik: int, forms, since: str | None) -> list[Filing]:
        first = self._get(f"{SUBMISSIONS}/CIK{int(cik):010d}.json").json()
        pages = [first["filings"]["recent"]]
        for extra in first["filings"].get("files", []):
            if since and extra.get("filingTo", "9999") < since:
                continue  # that page is all older than we want
            pages.append(self._get(f"{SUBMISSIONS}/{extra['name']}").json())
        found = {}
        for page in pages:
            for accession, form, filed, period, document in zip(
                    page["accessionNumber"], page["form"], page["filingDate"],
                    page["reportDate"], page["primaryDocument"]):
                if form in forms and (not since or filed >= since):
                    found[accession] = Filing(int(cik), accession, form, filed, period or "",
                                              document or "")
        return list(found.values())

    def document(self, filing: Filing) -> bytes:
        return self._get(filing.url).content

    def quarter(self, year: int, quarter: int, forms=ANNUAL) -> list[dict]:
        """Every filing of the given forms the SEC took in one quarter, from its
        index of all filings: cik, name, form, filed, accession. This is how a
        report is found when the company's SEC number isn't known."""
        import gzip

        body = self._get(f"{QUARTERS}/{int(year)}/QTR{int(quarter)}/master.gz").content
        try:
            body = gzip.decompress(body)
        except OSError:
            pass  # unpacked on the way here
        found = []
        for line in body.decode("latin-1").splitlines():
            # CIK|Company Name|Form Type|Date Filed|edgar/data/CIK/ACCESSION.txt
            try:
                rest, form, filed, path = line.rsplit("|", 3)
                cik, name = rest.split("|", 1)
                cik = int(cik)
            except ValueError:
                continue  # the heading
            if form in forms:
                found.append({"cik": cik, "name": name.strip(), "form": form, "filed": filed,
                              "accession": path.rsplit("/", 1)[-1].removesuffix(".txt")})
        return found
