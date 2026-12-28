"""What an untrusted file may cost to read, and what must not get lost in reading it.

The text a file turns into can be thousands of times its size. These tests hold the
loaders to bounded output, memory and time, with inputs that once broke each bound.
"""

from __future__ import annotations

import io
import json
import time
import tracemalloc
import zipfile

import pytest

from scrag import loaders
from scrag.ingest import load_documents
from scrag.loaders import LoaderError, TextTooLongError, extract_text, extract_upload

LIMIT = 1_000_000
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_CONTENT_TYPES = (
    f'<Types xmlns="{_PACKAGE}/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/'
    'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
)
_RELATIONSHIPS = (
    f'<Relationships xmlns="{_PACKAGE}/relationships"><Relationship Id="rId1" '
    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
    'Target="word/document.xml"/></Relationships>'
)


def docx_bytes(body: str, *, prolog: str = "", namespace: str = _W) -> bytes:
    """The smallest valid DOCX around the XML of its body."""
    document = (
        f'<?xml version="1.0" encoding="UTF-8"?>{prolog}'
        f'<w:document xmlns:w="{namespace}" xmlns:mc="{_MC}"><w:body>{body}</w:body></w:document>'
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
        archive.writestr("_rels/.rels", _RELATIONSHIPS)
        archive.writestr("word/document.xml", document)
    return buffer.getvalue()


def read_docx(body: str, **options: str) -> list[str]:
    data = docx_bytes(body, **options)
    return extract_upload(data, "file.docx", max_bytes=LIMIT).split("\n\n")


def _with_zip_version(data: bytes, version: int) -> bytes:
    """``data`` with "version needed to extract" changed in its first directory entry."""
    at = data.index(b"PK\x01\x02") + 6
    return data[:at] + bytes([version]) + data[at + 1 :]


def p(text: str) -> str:
    return f'<w:p><w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'


def tc(content: str, properties: str = "") -> str:
    return f"<w:tc><w:tcPr>{properties}</w:tcPr>{content}</w:tc>"


# --- output, memory and time -----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("wide.csv", ("h" * 50_000 + ",k\n" + "x,1\n" * 2_000).encode()),
        ("deep.json", ('{"' + "k" * 50_000 + '":[' + ",".join("0" * 2_000) + "]}").encode()),
    ],
)
def test_a_long_label_is_not_repeated_without_limit(name, data):
    # 58 KB in, 100 million characters out.
    tracemalloc.start()
    try:
        with pytest.raises(TextTooLongError, match="limit"):
            extract_upload(data, name, max_bytes=LIMIT, max_chars=400_000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 10_000_000


def test_without_a_stated_limit_the_text_may_grow_with_the_file(tmp_path):
    path = tmp_path / "wide.csv"
    path.write_text("h" * 50_000 + ",k\n" + "x,1\n" * 2_000, encoding="utf-8")
    with pytest.raises(TextTooLongError):
        extract_text(path, max_bytes=LIMIT)
    path.write_text("name of the column,k\n" + "x,1\n" * 2_000, encoding="utf-8")
    assert extract_text(path, max_bytes=LIMIT).count("name of the column: x; k: 1") == 2_000


def test_a_long_json_key_over_empty_lists_takes_no_time():
    data = ('{"' + "k" * 400_000 + '":[' + ",".join(["[]"] * 150_000) + ',"end"]}').encode()
    start = time.perf_counter()
    text = extract_upload(data, "empty.json", max_bytes=LIMIT, max_chars=LIMIT)
    assert text.endswith("[150000]: end")
    assert time.perf_counter() - start < 3


@pytest.mark.parametrize("unit", ["<a ", "<!", "<!--", "</", "<?", "&", "<title>", "<nav>x&"])
def test_html_that_never_finishes_a_tag_takes_no_time(unit):
    markup = "<p>Start</p>" + unit * (LIMIT // 2 // len(unit))
    start = time.perf_counter()
    assert extract_upload(markup.encode(), "open.html", max_bytes=LIMIT).startswith("Start")
    assert time.perf_counter() - start < 3


def test_a_docx_cell_that_claims_a_million_columns_counts_once():
    wide = tc(p("Total"), '<w:gridSpan w:val="1000000"/>')
    start = time.perf_counter()
    assert read_docx(f"<w:tbl><w:tr>{wide}{tc(p('90'))}</w:tr></w:tbl>") == ["Total | 90"]
    assert time.perf_counter() - start < 1


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("<w:p/>" * 2_000, "XML elements"),
        ("<w:p>" * 1_000 + "</w:p>" * 1_000, "nested too deeply"),
        ("<w:p " + " ".join(f'a{i}=""' for i in range(20_000)) + "/>", "a tag of over"),
        (f'<x:p xmlns:x="{"u" * 5_000}"/>', "overlong namespace"),
    ],
    ids=["elements", "depth", "attributes", "namespace"],
)
def test_docx_xml_that_only_fills_the_memory_is_refused(monkeypatch, body, reason):
    monkeypatch.setattr(loaders, "DOCX_MAX_ELEMENTS", 1_500)
    monkeypatch.setattr(loaders, "DOCX_MAX_TAG_BYTES", 100_000)
    with pytest.raises(LoaderError, match=reason):
        read_docx(body)


def test_docx_text_is_bounded_too():
    label = tc(p("n" * 50_000), '<w:vMerge w:val="restart"/>')
    rows = f"<w:tr>{label}</w:tr>" + f"<w:tr>{tc('<w:p/>', '<w:vMerge/>')}</w:tr>" * 1_000
    with pytest.raises(TextTooLongError):
        extract_upload(
            docx_bytes(f"<w:tbl>{rows}</w:tbl>"), "f.docx", max_bytes=LIMIT, max_chars=400_000
        )


def test_cells_that_claim_no_column_do_not_repeat_the_label_above_them():
    label = tc(p("n" * 50_000), '<w:vMerge w:val="restart"/>')
    below = tc("<w:p/>", '<w:gridSpan w:val="0"/><w:vMerge/>') * 2_000
    data = docx_bytes(f"<w:tbl><w:tr>{label}</w:tr><w:tr>{below}</w:tr></w:tbl>")
    tracemalloc.start()
    try:
        extract_upload(data, "f.docx", max_bytes=LIMIT, max_chars=400_000)
        assert tracemalloc.get_traced_memory()[1] < 10_000_000
    finally:
        tracemalloc.stop()


def test_reading_a_docx_stops_when_its_time_is_up(monkeypatch):
    monkeypatch.setattr(loaders, "EXTRACTION_BUDGET_S", -1.0)
    with pytest.raises(LoaderError, match="took over"):
        read_docx(p("slow"))


def test_a_docx_cannot_declare_entities():
    laughs = '<!DOCTYPE d [<!ENTITY a "ha"><!ENTITY b "&a;&a;&a;">]>'
    with pytest.raises(LoaderError, match="document type"):
        read_docx(p("&b;"), prolog=laughs)


# --- nothing a reader sees gets lost ---------------------------------------------------


def test_docx_keeps_inserted_text_and_drops_deleted_text():
    body = (
        '<w:p><w:r><w:t xml:space="preserve">The fee is </w:t></w:r>'
        '<w:del w:id="1"><w:r><w:delText>400 EUR</w:delText></w:r></w:del>'
        '<w:ins w:id="2"><w:r><w:t>500 EUR</w:t></w:r></w:ins>'
        '<w:moveFrom w:id="3"><w:r><w:t> once</w:t></w:r></w:moveFrom>'
        '<w:r><w:t xml:space="preserve"> per month</w:t></w:r></w:p>'
    )
    assert read_docx(body) == ["The fee is 500 EUR per month"]


def test_docx_keeps_content_controls_links_and_nested_tables():
    control = f"<w:sdt><w:sdtPr/><w:sdtContent>{p('Contract 7')}</w:sdtContent></w:sdt>"
    link = "<w:p><w:hyperlink><w:r><w:t>Terms</w:t></w:r></w:hyperlink></w:p>"
    inner = f"<w:tbl><w:tr>{tc(p('Mon'))}{tc(p('9-17'))}</w:tr></w:tbl>"
    table = f"<w:tbl><w:tr>{tc(p('Shop'))}{tc(p('Hours') + inner + '<w:p/>')}</w:tr></w:tbl>"
    assert read_docx(control + link + table + p("End")) == [
        "Contract 7",
        "Terms",
        "Shop | Hours",
        "Mon | 9-17",
        "End",
    ]


def test_docx_text_boxes_are_read_once():
    box = f"<w:txbxContent>{p('Boxed')}</w:txbxContent>"
    choice = f"<mc:Choice>{box}</mc:Choice><mc:Fallback>{box}</mc:Fallback>"
    body = (
        "<w:p><w:r><w:t>Before</w:t></w:r><w:r>"
        f"<mc:AlternateContent>{choice}</mc:AlternateContent></w:r></w:p>"
    )
    assert read_docx(body) == ["Before", "Boxed"]


def test_merged_docx_cells_name_every_row_but_only_once_per_row():
    def row(first: str, *others: str) -> str:
        return f"<w:tr>{first}{''.join(tc(p(text)) for text in others)}</w:tr>"

    table = (
        row(tc(p("Prices"), '<w:gridSpan w:val="3"/>'))
        + row(tc(p("North"), '<w:vMerge w:val="restart"/>'), "Jan", "10")
        + row(tc("<w:p/>", "<w:vMerge/>"), "Feb", "20")
        + row(tc(p("South")), "Jan", "30")
    )
    assert read_docx(f"<w:tbl>{table}</w:tbl>") == [
        "Prices",
        "North | Jan | 10",
        "North | Feb | 20",
        "South | Jan | 30",
    ]


def test_docx_breaks_and_tabs_but_not_tab_stops():
    body = (
        '<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr>'
        "<w:r><w:t>a</w:t><w:tab/><w:t>b</w:t><w:br/><w:t>c</w:t><w:noBreakHyphen/><w:t>d</w:t>"
        '<w:br w:type="page"/></w:r></w:p>'
    )
    assert read_docx(body) == ["a\tb\nc-d"]


def test_a_docx_saved_as_strict_open_xml_is_read():
    strict = "http://purl.oclc.org/ooxml/wordprocessingml/main"
    assert read_docx(p("Strict"), namespace=strict) == ["Strict"]


# --- every failure is a LoaderError ----------------------------------------------------


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("big-number.json", b'{"a":' + b"9" * 5_000 + b"}"),
        ("cut-off.docx", docx_bytes(p("text") + "<w:p>")),
        ("future-zip.docx", _with_zip_version(docx_bytes(p("text")), 99)),
    ],
)
def test_a_file_its_parser_cannot_take_is_unreadable_not_a_crash(name, data):
    with pytest.raises(LoaderError):
        extract_upload(data, name, max_bytes=LIMIT)


def test_one_file_that_crashes_its_parser_does_not_stop_an_ingestion(tmp_path):
    (tmp_path / "a.json").write_bytes(b'{"a":' + b"9" * 5_000 + b"}")
    (tmp_path / "b.json").write_text(json.dumps({"fee": 500}), encoding="utf-8")
    assert load_documents(tmp_path) == [("b.json", "fee: 500")]
