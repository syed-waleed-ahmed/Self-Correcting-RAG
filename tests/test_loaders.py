"""Document format loaders and ingestion limits."""

from __future__ import annotations

import json

import pytest

from scrag.ingest import load_documents
from scrag.loaders import LoaderError, extract_text, extract_upload

LIMIT = 1_000_000


def _minimal_pdf(text: str) -> bytes:
    """Build a valid one-page PDF whose page draws ``text`` (computed xref offsets)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        + b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def test_html_drops_scripts_and_keeps_text(tmp_path):
    path = tmp_path / "page.html"
    path.write_text(
        "<html><head><style>p{}</style><script>alert('x')</script></head>"
        "<body><h1>Guardrails</h1><p>Drop off-topic &amp; harmful text.</p></body></html>",
        encoding="utf-8",
    )
    text = extract_text(path, max_bytes=LIMIT)
    assert "Guardrails" in text
    assert "Drop off-topic & harmful text." in text
    assert "alert" not in text and "p{}" not in text


def _html(markup: str) -> list[str]:
    return extract_upload(markup.encode(), "page.html", max_bytes=LIMIT).splitlines()


@pytest.mark.parametrize(
    "table",
    [
        "<table><tr><th>Plan</th><th>Users</th></tr><tr><td>Basic</td><td>10</td></tr></table>",
        "<table><tr><th>Plan<th>Users<tr><td>Basic<td>10</table>",  # end tags are optional
        (
            "<table>\n <tr>\n  <th>Plan</th>\n  <th>\n   Users\n  </th>\n </tr>\n"
            " <tr>\n  <td>Basic</td>\n\n  <td>10</td>\n </tr>\n</table>"
        ),
        (
            "<table><tr><th><p>Plan</p></th><th><b>Us</b>ers</th></tr>"
            "<tr><td><div>Basic</div></td><td><script>x()</script><p>10</p><br></td></tr></table>"
        ),
    ],
    ids=["one line", "no end tags", "indented", "tags inside the cells"],
)
def test_the_cells_of_an_html_table_row_stay_apart_on_one_line(table):
    assert _html(f"Prices{table}Valid in 2026.") == [
        "Prices",
        "Plan | Users",
        "Basic | 10",
        "Valid in 2026.",
    ]


def test_empty_html_cells_and_rows_leave_no_separator_behind():
    table = "<tr><td></td><td>Users</td><td> </td></tr><tr><td></td><td>&nbsp;</td></tr>"
    assert _html(f"<table>{table}<tr><td>Basic</td><td><p></p></td><td>50</td></tr></table>") == [
        "Users",
        "Basic | 50",
    ]


def test_paragraphs_inside_an_html_cell_keep_their_line_breaks():
    cells = "<td><p>Basic</p><p>for small teams</p></td><td>one<br>two</td>"
    assert _html(f"<table><tr>{cells}</tr></table>") == ["Basic", "for small teams | one", "two"]


def test_a_table_inside_an_html_cell_keeps_its_own_rows():
    inner = "<table><tr><td>Mon</td><td>9-17</td></tr><tr><td>Sat</td><td>closed</td></tr></table>"
    assert _html(
        f"<table><tr><td>Shop</td><td>Hours{inner}by phone</td><td>Rome</td></tr></table>"
    ) == ["Shop | Hours", "Mon | 9-17", "Sat | closed", "by phone | Rome"]
    # Without end tags only </table> says where the inner table stops.
    assert _html("<table><tr><td>Hours<table><tr><td>Mon<td>9-17</table><td>Rome</table>") == [
        "Hours",
        "Mon | 9-17",
        "Rome",
    ]


def test_html_terms_and_definitions_get_a_line_each():
    terms = "<dl><dt>Refund window</dt><dd>30 days</dd><dt>Fee<dd>5 euros</dl>"
    assert _html(terms) == ["Refund window", "30 days", "Fee", "5 euros"]


@pytest.mark.parametrize(
    ("markup", "lines"),
    [
        ("<p>Contact</p>Head of R&D", ["Contact", "Head of R&D"]),
        ("Research & R&D", ["Research & R&D"]),
        ("<p>Contact</p>5 <", ["Contact", "5 <"]),
        ("<p>Contact</p>R&D<!-- never closed", ["Contact", "R&D"]),
        ("<p>Contact</p>R&D<script>never('closed')", ["Contact", "R&D"]),
    ],
)
def test_the_text_after_the_last_html_tag_is_kept(markup, lines):
    assert _html(markup) == lines


@pytest.mark.parametrize(
    "tag",
    ["article", "header", "footer", "main", "nav", "aside", "blockquote", "figcaption", "address"]
    + ["details", "summary", "form", "fieldset", "legend", "pre", "ul", "ol", "option", "title"],
)
def test_words_of_neighbouring_html_blocks_do_not_run_together(tag):
    assert _html(f"before<{tag}>one</{tag}><{tag}>two</{tag}>after") == [
        "before",
        "one",
        "two",
        "after",
    ]


def test_inline_html_tags_do_not_split_a_word():
    assert _html("<p><b>R</b>etrieval<sup>2</sup> <a href='/x'>guard</a>rail</p>") == [
        "Retrieval2 guardrail"
    ]


def test_csv_rows_become_labelled_lines(tmp_path):
    path = tmp_path / "models.csv"
    path.write_text("model,dim\nall-MiniLM-L6-v2,384\n", encoding="utf-8")
    assert extract_text(path, max_bytes=LIMIT) == "model: all-MiniLM-L6-v2; dim: 384"


def _csv(text: str, encoding: str = "utf-8") -> list[str]:
    return extract_upload(text.encode(encoding), "table.csv", max_bytes=LIMIT).splitlines()


def test_a_semicolon_csv_keeps_its_decimal_commas_and_every_column():
    # What Excel writes where the comma is the decimal mark (Italy, Germany, France, ...).
    assert _csv("Prodotto;Prezzo;Scorte\nCaffè;12,50;3\nTè;1.250,00;40\n") == [
        "Prodotto: Caffè; Prezzo: 12,50; Scorte: 3",
        "Prodotto: Tè; Prezzo: 1.250,00; Scorte: 40",
    ]


@pytest.mark.parametrize("delimiter", ["\t", "|"])
def test_other_delimiters_are_recognised(delimiter):
    table = "Product,Price,Stock\nCoffee,12.50,3\n".replace(",", delimiter)
    assert _csv(table) == ["Product: Coffee; Price: 12.50; Stock: 3"]


def test_the_delimiter_line_that_excel_understands_is_used_and_dropped():
    assert _csv("sep=;\nProduct;Price\nCoffee;12,50\n") == ["Product: Coffee; Price: 12,50"]


def test_semicolons_and_commas_inside_a_comma_csv_stay_text():
    assert _csv('Product,Tags,Note\nCoffee,hot;dark,"strong, bitter"\nTea,hot;green,mild\n') == [
        "Product: Coffee; Tags: hot;dark; Note: strong, bitter",
        "Product: Tea; Tags: hot;green; Note: mild",
    ]


@pytest.mark.parametrize("title", ["Sales report", "Sales report,,", "Sales report 2026,,,"])
def test_a_title_above_the_table_does_not_replace_the_header(title):
    assert _csv(f"{title}\n\nProduct,Price,Stock\nCoffee,12.50,3\n") == [
        title.rstrip(","),
        "Product: Coffee; Price: 12.50; Stock: 3",
    ]


def test_a_title_with_a_comma_does_not_hide_the_semicolons():
    assert _csv("Vendite, 2026\nProdotto;Prezzo\nCaffè;12,50\n") == [
        "Vendite, 2026",
        "Prodotto: Caffè; Prezzo: 12,50",
    ]


def test_cells_without_a_column_name_are_kept():
    assert _csv("Product,Price\nCoffee,12.50,sold out\nTea,3\n") == [
        "Product: Coffee; Price: 12.50; column 3: sold out",
        "Product: Tea; Price: 3",
    ]
    assert _csv(",price\n0,12\n1,13\n") == ["column 1: 0; price: 12", "column 1: 1; price: 13"]


def test_a_row_of_data_never_becomes_the_header():
    assert _csv("Name,,\nCoffee,12.50,3\nTea,3.20,40\n") == [
        "Name: Coffee; column 2: 12.50; column 3: 3",
        "Name: Tea; column 2: 3.20; column 3: 40",
    ]


def test_a_csv_in_the_western_windows_encoding_is_read():
    assert _csv("Prodotto;Prezzo\nCaffè;5 €\n", "cp1252") == ["Prodotto: Caffè; Prezzo: 5 €"]


@pytest.mark.parametrize(
    "data",
    [
        "Продукт;Цена\nКофе;12,50\n".encode("cp1251"),  # would turn into "Ïðîäóêò"
        b"a;b\n\x01\x02\xff;1\n",
        b"a;b\n\x81;1\n",
    ],
)
def test_a_csv_that_would_be_misread_is_refused(data):
    with pytest.raises(LoaderError, match="UTF-8"):
        extract_upload(data, "table.csv", max_bytes=LIMIT)


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("t.csv", "Product,Price\nCoffee,12\n", "Product: Coffee; Price: 12"),
        ("t.json", '{"price": 12}', "price: 12"),
        ("t.txt", "Refunds take 30 days.", "Refunds take 30 days."),
    ],
)
def test_the_byte_order_mark_of_windows_programs_is_dropped(name, content, expected):
    assert extract_upload(content.encode("utf-8-sig"), name, max_bytes=LIMIT) == expected


def test_json_is_flattened_to_paths(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"retrieval": {"mode": "hybrid", "k": [3, 5]}}), encoding="utf-8")
    text = extract_text(path, max_bytes=LIMIT)
    assert "retrieval.mode: hybrid" in text
    assert "retrieval.k[1]: 5" in text


def test_invalid_json_is_a_loader_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(LoaderError):
        extract_text(path, max_bytes=LIMIT)


def test_pdf_text_extraction(tmp_path):
    pytest.importorskip("pypdf")
    path = tmp_path / "doc.pdf"
    path.write_bytes(_minimal_pdf("Hybrid retrieval fuses rankings"))
    assert "Hybrid retrieval fuses rankings" in extract_text(path, max_bytes=LIMIT)


def test_pdf_page_limit(tmp_path):
    pytest.importorskip("pypdf")
    path = tmp_path / "doc.pdf"
    path.write_bytes(_minimal_pdf("one page"))
    with pytest.raises(LoaderError, match="page limit"):
        extract_text(path, max_bytes=LIMIT, max_pdf_pages=0)


def test_a_pdf_that_crashes_its_parser_is_unreadable():
    pytest.importorskip("pypdf")
    data = _minimal_pdf("Hello").replace(b"BT", b"[]")  # a TypeError inside pypdf
    with pytest.raises(LoaderError, match="unreadable"):
        extract_upload(data, "doc.pdf", max_bytes=LIMIT)


def test_docx_paragraphs_and_tables(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("The evaluator scores grounding.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "threshold"
    table.rows[0].cells[1].text = "0.7"
    path = tmp_path / "doc.docx"
    document.save(str(path))
    text = extract_text(path, max_bytes=LIMIT)
    assert "The evaluator scores grounding." in text
    assert "threshold | 0.7" in text


def test_oversized_and_unsupported_files_are_rejected(tmp_path):
    big = tmp_path / "big.txt"
    big.write_text("x" * 100, encoding="utf-8")
    with pytest.raises(LoaderError, match="limit"):
        extract_text(big, max_bytes=10)
    with pytest.raises(LoaderError, match="unsupported"):
        extract_text(tmp_path / "image.png", max_bytes=LIMIT)


def test_load_documents_mixes_formats_and_skips_bad_files(tmp_path):
    (tmp_path / "a.md").write_text("# Title\nbody", encoding="utf-8")
    (tmp_path / "b.html").write_text("<p>html body</p>", encoding="utf-8")
    (tmp_path / "c.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "d.png").write_bytes(b"\x89PNG")  # not a supported suffix: ignored
    (tmp_path / "e.txt").write_text("y" * 50, encoding="utf-8")
    docs = dict(load_documents(tmp_path, max_bytes=40))
    assert set(docs) == {"a.md", "b.html"}  # c.json invalid, e.txt too big


def test_line_endings_do_not_change_document_hashes(tmp_path):
    """A Windows (CRLF) checkout must fingerprint the corpus like a Linux build."""
    from scrag.ingest import content_hash

    (tmp_path / "lf").mkdir()
    (tmp_path / "crlf").mkdir()
    (tmp_path / "lf" / "a.txt").write_bytes(b"line one\nline two\n")
    (tmp_path / "crlf" / "a.txt").write_bytes(b"line one\r\nline two\r\n")
    lf = dict(load_documents(tmp_path / "lf"))["a.txt"]
    crlf = dict(load_documents(tmp_path / "crlf"))["a.txt"]
    assert lf == crlf
    assert content_hash(lf) == content_hash(crlf)


def test_docx_tables_stay_where_they_are_in_the_text(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Prices in 2025:")
    document.add_table(rows=1, cols=2).rows[0].cells[0].text = "Pump 90"
    document.add_paragraph("Prices in 2026:")
    document.add_table(rows=1, cols=2).rows[0].cells[0].text = "Pump 95"
    path = tmp_path / "prices.docx"
    document.save(str(path))
    text = extract_text(path, max_bytes=1_000_000)
    assert text.split("\n\n") == ["Prices in 2025:", "Pump 90", "Prices in 2026:", "Pump 95"]


def test_json_keeps_its_own_words_for_missing_and_logical_values(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        '{"end": null, "active": true, "price": 12.5, "note": "None"}', encoding="utf-8"
    )
    assert extract_text(path, max_bytes=1_000).splitlines() == [
        "end: null",
        "active: true",
        "price: 12.5",
        "note: None",
    ]


@pytest.mark.parametrize("encoding", ["cp1252", "utf-16", "utf-8-sig"])
def test_text_files_from_windows_programs_can_be_read(tmp_path, encoding):
    path = tmp_path / "notes.txt"
    path.write_bytes("Der Müller zahlt 12 €.".encode(encoding))
    assert extract_text(path, max_bytes=1_000) == "Der Müller zahlt 12 €."
