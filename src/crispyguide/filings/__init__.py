"""Company filings: the text of annual reports from the SEC, and what changed in it.

- edgar.py: the SEC's EDGAR service: which reports a company filed, and the documents.
- corpus.py: the reports kept on the NAS, and the index of what's there.
- text.py: a report's HTML as plain text, and its risk-factor and discussion sections.
- changes.py: how much each report's wording changed from the year before.
- study.py: whether the companies that changed most did worse afterwards.

Published research ("Lazy Prices", Cohen, Malloy and Nguyen) finds that companies
whose reports change a lot from one year to the next go on to underperform. The
pilot tests that on companies that have been in the S&P 500 since 2010.

The SEC asks automated clients to say who they are: set CG_SEC_CONTACT in .env to
a name and an email address before fetching anything.
"""
