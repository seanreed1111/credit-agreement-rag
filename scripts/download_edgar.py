"""Download the 19 Quantum term loan filings from SEC EDGAR into data/raw/.

Run on your own machine (sec.gov refuses cloud workspaces):

    export EDGAR_USER_AGENT="credit-agreement-rag/0.1 Your Name you@example.com"
    uv run python scripts/download_edgar.py          # --force refetches everything

Then commit corpus/manifest.lock.json.
"""

import sys

from credit_agreement_rag.download import run

if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
