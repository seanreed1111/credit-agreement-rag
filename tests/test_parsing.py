"""HtmlParser on small hand-made fixtures."""

from datetime import date
from pathlib import Path

import pytest

from credit_agreement_rag.models import ManifestEntry, ParsedDocument
from credit_agreement_rag.parsing import HtmlParser, section_heading

FIXTURES = Path(__file__).parent / "fixtures"


def _entry(doc_id: str = "base") -> ManifestEntry:
    return ManifestEntry(
        id=doc_id,
        title="Term Loan Credit and Security Agreement",
        doc_date=date(2021, 8, 5),
        accession="0000709283-21-000041",
        filename="x.htm",
        expect_text="term loan",
    )


@pytest.fixture(scope="module")
def agreement() -> ParsedDocument:
    return HtmlParser().parse(_entry(), (FIXTURES / "agreement.htm").read_bytes())


def _texts(doc: ParsedDocument) -> list[str]:
    return [b.text for b in doc.blocks]


def test_document_metadata(agreement: ParsedDocument) -> None:
    assert agreement.doc_id == "base"
    assert agreement.doc_date == date(2021, 8, 5)
    assert [b.order for b in agreement.blocks] == list(range(len(agreement.blocks)))


def test_drops_scripts_styles_hidden_and_comments(agreement: ParsedDocument) -> None:
    joined = "\n".join(_texts(agreement))
    for gone in ("tracking", "HIDDEN", "margin", "comment", "Exhibit 10.1"):
        assert gone not in joined


def test_one_block_per_paragraph_and_br_newline(agreement: ParsedDocument) -> None:
    texts = _texts(agreement)
    assert texts[0] == "TERM LOAN CREDIT AND SECURITY AGREEMENT"
    assert texts[1] == "QUANTUM CORPORATION\n(AS BORROWER)"
    assert "Dated as of August 5, 2021" in texts  # nbsp collapsed


def test_list_items_and_mixed_div(agreement: ParsedDocument) -> None:
    texts = _texts(agreement)
    assert "first list item" in texts and "second list item" in texts
    i = texts.index("Loose text directly in a div")
    assert texts[i + 1 : i + 3] == ["and a paragraph inside it", "trailing text"]


def test_table_rows_join_cells_and_skip_empty_rows(agreement: ParsedDocument) -> None:
    texts = _texts(agreement)
    assert "Period | Minimum Liquidity" in texts
    assert "Fiscal quarter ending September 30, 2021 | $20,000,000" in texts
    assert not any(t.strip(" |") == "" for t in texts)


def test_original_text_keeps_curly_quotes_search_text_straightens(
    agreement: ParsedDocument,
) -> None:
    block = next(b for b in agreement.blocks if "Closing Date" in b.text and "shall" in b.text)
    assert block.text == "\u201cClosing Date\u201d shall mean August 5, 2021."
    assert block.search_text == '"Closing Date" shall mean August 5, 2021.'


def test_section_and_definition_labels(agreement: ParsedDocument) -> None:
    by_text = {b.text: b.section_label for b in agreement.blocks}
    assert by_text["ARTICLE I"] == "ARTICLE I"
    assert by_text["Section 1.2 Definitions. As used herein:"] == "Section 1.2 Definitions"
    assert (
        by_text["\u201cClosing Date\u201d shall mean August 5, 2021."]
        == 'Section 1.2 Definitions, definition of "Closing Date"'
    )
    assert (
        by_text["(a) a continuation of the Material Indebtedness definition."]
        == 'Section 1.2 Definitions, definition of "Material Indebtedness"'
    )
    fiscal = "7.12 Fiscal Year and Accounting Changes. Change its fiscal year from March 31."
    assert by_text[fiscal] == "7.12 Fiscal Year and Accounting Changes"
    assert by_text["first list item"] == "7.12 Fiscal Year and Accounting Changes"
    assert by_text["TERM LOAN CREDIT AND SECURITY AGREEMENT"] is None


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("ARTICLE X EVENTS OF DEFAULT", "ARTICLE X EVENTS OF DEFAULT"),
        ("Section 10.1 Events of Default.", "Section 10.1 Events of Default"),
        ("3. Conditions Precedent. This Amendment shall", "3. Conditions Precedent"),
        ("Recital A", "Recital A"),
        ("Exhibit A Conformed Credit Agreement", "Exhibit A Conformed Credit Agreement"),
        ("6.5 [Reserved]", "6.5 [Reserved]"),
        ("The Borrower shall pay", None),
        ("$3,000,000 or more", None),
    ],
)
def test_section_heading(text: str, label: str | None) -> None:
    assert section_heading(text) == label


def test_v1_keeps_struck_redline_text() -> None:
    doc = HtmlParser().parse(_entry("a16"), (FIXTURES / "redline.htm").read_bytes())
    texts = _texts(doc)
    maturity = next(t for t in texts if "Maturity Date" in t)
    assert "the fifth anniversary of the Closing Date" in maturity  # struck <s>
    assert "September 18, 2028" in maturity  # inserted
    assert "3.2 LIBORSOFR Provisions" in texts  # <del> and <ins> merge, as in the real filings
    margin = next(t for t in texts if "Applicable Margin" in t)
    assert "8.75%" in margin and "7.00%" in margin  # line-through span kept
