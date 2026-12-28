"""Text extraction for supported document formats.

Every loader turns a file into plain text, or raises :class:`LoaderError` with a
reason that ingestion logs before skipping the file (one bad file never aborts
an ingestion). PDF needs the optional ``docs`` extra
(``pip install "self-correcting-rag[docs]"``); everything else is stdlib.

Untrusted input (uploads) gets extra checks before any parser sees it:
:func:`sniff_upload` verifies the bytes really are the format the extension
claims, DOCX containers are inspected for zip bombs before anything is
inflated, the text is measured while it is built, and every parser failure
becomes a :class:`LoaderError` instead of an unhandled exception.
"""

from __future__ import annotations

import codecs
import csv
import io
import json
import re
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from itertools import islice
from pathlib import Path
from typing import IO, Any
from xml.parsers import expat

# Labels repeat on every line, so the text may outgrow the file, but not without end.
MAX_CHARS_PER_BYTE = 10
# Checked between the pages of a PDF, so one pathological page can still run long.
EXTRACTION_BUDGET_S = 30.0

# A DOCX is a ZIP of XML parts. These bound what one may expand to, checked from
# the ZIP directory before anything is inflated (zipfile never inflates an entry
# past its declared size, so the declared sizes are a real bound).
DOCX_MAX_ENTRIES = 2_000
DOCX_MAX_UNCOMPRESSED_BYTES = 30_000_000
DOCX_MAX_RATIO = 200  # inflated/compressed size, for entries over 1 MB
# The XML parser keeps open elements and unfinished tags (with all their attributes) in memory.
DOCX_MAX_ELEMENTS = 1_000_000
DOCX_MAX_DEPTH = 500
DOCX_MAX_TAG_BYTES = 2_000_000

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"

# Excel writes semicolons where the comma is the decimal mark. The comma is last: a
# file that would also split evenly at another mark has decimal commas in every row.
_CSV_DELIMITERS = ";\t|,"
_CSV_SAMPLE_ROWS = 200
_CSV_SEP_LINE = re.compile(r"sep=([;,|\t])\n", re.IGNORECASE)
_NUMBER_CHARS = frozenset("0123456789.,+-% ")


class LoaderError(Exception):
    """A file could not be turned into text (reason is in the message)."""


class TextTooLongError(LoaderError):
    """The file has more text than the caller accepts."""

    def __init__(self, max_chars: int) -> None:
        super().__init__(f"more than {max_chars} characters of text (limit)")


class _Output:
    """The text of one file in parts, refused as soon as it is too long.

    Once everything is built is too late: a long column name repeated on every row turns
    a few kilobytes into gigabytes.
    """

    def __init__(self, max_chars: int) -> None:
        self.parts: list[str] = []
        self.max_chars = max_chars
        self._room = max_chars + 1

    def add(self, text: str) -> None:
        self._room -= len(text) + 1  # a separator follows
        if self._room < 0:
            raise TextTooLongError(self.max_chars)
        self.parts.append(text)


class _Deadline:
    def __init__(self) -> None:
        self._end = time.monotonic() + EXTRACTION_BUDGET_S

    def check(self) -> None:
        if time.monotonic() > self._end:
            raise LoaderError(f"text extraction took over {EXTRACTION_BUDGET_S:g}s")


def _read_text(path: Path, *, allow_windows: bool = False) -> str:
    data = path.read_bytes()
    unicode_text = data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    try:
        # Without the mark that Windows programs put first.
        text = data.decode("utf-16" if unicode_text else "utf-8-sig")
    except UnicodeDecodeError as exc:
        windows = _windows_text(data) if allow_windows else None
        if windows is None:
            raise LoaderError("not valid UTF-8 text") from exc
        text = windows
    if "\x00" in text:  # valid UTF-8, but a binary file renamed to a text type
        raise LoaderError("binary content (NUL bytes) in a text file")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _windows_text(data: bytes) -> str | None:
    """``data`` as Windows-1252, or None where that would only produce wrong letters.

    Nearly every byte is some character there, so binary data (control characters) and
    other alphabets (mostly accented letters) have to be told apart by the result.
    """
    try:
        text = data.decode("cp1252")
    except UnicodeDecodeError:
        return None
    letters = [char for char in text if char.isalpha()]
    accented = sum(char > "\x7f" for char in letters)
    if accented * 3 > len(letters) or any(char < " " and char not in "\t\r\n" for char in text):
        return None
    return text


def storable_text(text: str) -> str:
    """``text`` without what a database refuses: NUL characters and lone surrogates.

    PDF fonts and JSON escapes can produce both, and so can a model.
    """
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")


def storable_json(value: Any) -> Any:
    """:func:`storable_text` for every text in a JSON value."""
    if isinstance(value, str):
        return storable_text(value)
    if isinstance(value, dict):
        return {storable_json(key): storable_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [storable_json(item) for item in value]
    return value


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "template", "svg"}
    # What a browser puts on lines of its own, and the options of a list.
    _BLOCK = (
        {"address", "article", "aside", "blockquote", "body", "br", "caption", "center", "dd"}
        | {"details", "dialog", "dir", "div", "dl", "dt", "fieldset", "figcaption", "figure"}
        | {"footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "head", "header", "hgroup", "hr"}
        | {"legend", "li", "main", "menu", "nav", "ol", "optgroup", "option", "p", "pre", "search"}
        | {"section", "select", "summary", "title", "ul"}
    )
    _ROW = {"table", "tr"}
    _CELL = {"td", "th"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[str] = []  # finished table rows, and the text between tables
        self._cells: list[str] = []  # finished cells of the current row
        self._parts: list[str] = []  # the current cell
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        else:
            self._break_at(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        else:
            self._break_at(tag)

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def _break_at(self, tag: str) -> None:
        # Start and end tags alike: HTML allows </td>, </tr>, </dt> and </dd> to be left out.
        if tag in self._BLOCK:
            self._parts.append("\n")
        elif tag in self._CELL:
            self._end_cell()
        elif tag in self._ROW:
            self.end_row()

    def _end_cell(self) -> None:
        lines = (" ".join(line.split()) for line in "".join(self._parts).splitlines())
        text = "\n".join(line for line in lines if line)
        if text:
            self._cells.append(text)
        self._parts.clear()

    def end_row(self) -> None:
        self._end_cell()
        if self._cells:
            self.rows.append(" | ".join(self._cells))  # as in load_docx
        self._cells.clear()


def html_to_text(markup: str) -> str:
    """Visible text of an HTML document (scripts, styles and markup dropped)."""
    parser = _TextExtractor()
    parser.feed(markup)
    parser.close()  # hands over the text after the last tag, which feed() may hold back
    parser.end_row()
    return "\n".join(parser.rows)


def load_html(path: Path, **_: Any) -> str:
    return html_to_text(_read_text(path))


def load_csv(path: Path, *, max_chars: int, **_: Any) -> str:
    """One line per row, every cell under its column's name; no cell is left out."""
    text = _read_text(path, allow_windows=True)  # Excel's plain "CSV" is not UTF-8
    stated = _CSV_SEP_LINE.match(text)
    if stated:
        text = text[stated.end() :]
    delimiter = stated[1] if stated else _csv_delimiter(text)
    try:
        read = csv.reader(io.StringIO(text), delimiter=delimiter)
        rows = [cells for row in read if any(cells := [cell.strip() for cell in row])]
    except csv.Error as exc:  # e.g. a field over csv.field_size_limit()
        raise LoaderError(f"invalid CSV ({exc})") from exc
    if not rows:
        return ""
    start = _csv_header_index(rows)
    header, body = rows[start], rows[start + 1 :]
    lines = _Output(max_chars)
    for row in rows[:start]:
        lines.add(", ".join(filter(None, row)))
    if not body:
        lines.add(", ".join(header))
    names = dict(enumerate(header))
    for row in body:
        named = ((names.get(i) or f"column {i + 1}", cell) for i, cell in enumerate(row))
        lines.add("; ".join(f"{name}: {cell}" for name, cell in named if cell))
    return "\n".join(lines.parts)


def _csv_delimiter(text: str) -> str:
    """The delimiter that gives most rows the same number of cells, and more than one."""
    best, best_fit = ",", (0.0, 0)
    for delimiter in _CSV_DELIMITERS:
        try:
            sample = islice(csv.reader(io.StringIO(text), delimiter=delimiter), _CSV_SAMPLE_ROWS)
            widths = [len(row) for row in sample if row]
        except csv.Error:
            continue
        counts = Counter(width for width in widths if width > 1)
        if not counts:
            continue
        width, count = max(counts.items(), key=lambda item: (item[1], item[0]))
        fit = (count / len(widths), width)
        if fit > best_fit:
            best, best_fit = delimiter, fit
    return best


def _csv_header_index(rows: list[list[str]]) -> int:
    """Where the header is: the first row, unless that is a title above the table."""
    counts = Counter(len(row) for row in rows)
    width = max(counts, key=lambda size: (counts[size], size))
    for index, row in enumerate(rows):
        filled = sum(map(bool, row))
        if row[0] and width > 1 and (filled == 1 or filled * 2 < width):
            continue  # a title, or a line such as "Period:;2026"
        has_names = not any(cell and _NUMBER_CHARS.issuperset(cell) for cell in row)
        return index if has_names else 0
    return 0


def _flatten_json(value: Any, path: list[str], lines: _Output) -> None:
    # ``path`` is joined only for a line of text: a long key above many empty lists costs nothing.
    if len(path) > 20:
        return
    if isinstance(value, dict):
        steps = ((f".{key}" if path else key, item) for key, item in value.items())
    elif isinstance(value, list):
        steps = ((f"[{i}]", item) for i, item in enumerate(value))
    else:
        text = value if isinstance(value, str) else json.dumps(value)  # null and true, not None
        lines.add(f"{''.join(path)}: {text}" if path else text)
        return
    for step, item in steps:
        path.append(step)
        _flatten_json(item, path, lines)
        path.pop()


def load_json(path: Path, *, max_chars: int, **_: Any) -> str:
    try:
        data = json.loads(_read_text(path))
    except json.JSONDecodeError as exc:
        raise LoaderError(f"invalid JSON ({exc.msg})") from exc
    lines = _Output(max_chars)
    _flatten_json(data, [], lines)
    return "\n".join(lines.parts)


def load_pdf(path: Path, *, max_chars: int, max_pdf_pages: int = 300, **_: Any) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise LoaderError('PDF support needs: pip install "self-correcting-rag[docs]"') from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise LoaderError("encrypted PDF")
        if len(reader.pages) > max_pdf_pages:
            raise LoaderError(f"{len(reader.pages)} pages exceeds the {max_pdf_pages}-page limit")
        deadline = _Deadline()
        pages = _Output(max_chars)
        for page in reader.pages:
            deadline.check()
            pages.add((page.extract_text() or "").strip())
        return "\n\n".join(pages.parts)
    except PdfReadError as exc:
        raise LoaderError(f"unreadable PDF ({exc})") from exc


def check_docx_container(data: bytes) -> None:
    """Refuse a DOCX whose ZIP container is malformed or would inflate too far."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except Exception as exc:  # BadZipFile, or NotImplementedError for an odd version number
        raise LoaderError("not a DOCX (corrupt ZIP container)") from exc
    if len(entries) > DOCX_MAX_ENTRIES:
        raise LoaderError(f"DOCX has {len(entries)} parts (limit {DOCX_MAX_ENTRIES})")
    names = {entry.filename for entry in entries}
    if not {"[Content_Types].xml", "word/document.xml"} <= names:
        raise LoaderError("not a DOCX (no word/document.xml)")
    total = sum(entry.file_size for entry in entries)
    if total > DOCX_MAX_UNCOMPRESSED_BYTES:
        raise LoaderError(f"DOCX inflates to {total} bytes (limit {DOCX_MAX_UNCOMPRESSED_BYTES})")
    for entry in entries:
        if entry.file_size > 1_000_000 and entry.file_size > DOCX_MAX_RATIO * max(
            entry.compress_size, 1
        ):
            raise LoaderError("DOCX part has a zip-bomb compression ratio")


_DOCX_SPACES = {"tab": "\t", "ptab": "\t", "br": "\n", "cr": "\n", "noBreakHyphen": "-"}
# No longer in the document (deleted or moved away), a second copy of a text box for old
# programs, or properties, where "tab" is a tab stop and a "Change" holds former values.
_DOCX_SKIPPED = frozenset(
    {"del", "moveFrom", "Fallback", "pPr", "rPr", "sdtPr", "tcPrChange", "trPrChange"}
)
_DOCX_READ = ("t", "p", "txbxContent", "tbl", "tr", "tc", "gridBefore", "gridSpan", "vMerge")
_DOCX_NAMESPACES = (
    "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "http://purl.oclc.org/ooxml/wordprocessingml/main",  # saved as "Strict Open XML"
    "http://schemas.openxmlformats.org/markup-compatibility/2006",
)
# "namespace}name", as the parser reports it -> name
_DOCX_TAGS = {
    f"{namespace}}}{tag}": tag
    for namespace in _DOCX_NAMESPACES
    for tag in (*_DOCX_READ, *_DOCX_SPACES, *_DOCX_SKIPPED)
}


@dataclass
class _DocxTable:
    """The row being read, and what the rows above it have open."""

    cells: list[str] = field(default_factory=list)  # finished cells of the row
    lines: list[str] = field(default_factory=list)  # finished paragraphs of the cell
    column: int = 0
    span: int = 1
    merge: str | None = None  # "restart" or "continue", in a vertically merged cell
    merged: dict[int, str] = field(default_factory=dict)  # by column: the text of that cell

    def take_lines(self) -> None:
        text = "\n".join(self.lines).strip()
        self.lines.clear()
        if self.merge == "continue":  # the cell above names this row as well
            text = text or self.merged.get(self.column, "")
        elif self.merge == "restart" and text:
            self.merged.setdefault(self.column, text)
        if text:
            self.cells.append(text)

    def end_cell(self) -> None:
        self.take_lines()
        if self.merge is None:
            self.merged.pop(self.column, None)
        self.column += self.span
        self.span, self.merge = 1, None

    def take_row(self) -> str:
        row = " | ".join(self.cells)
        self.cells.clear()
        return row


class _DocxReader:
    """Collects the visible text of ``word/document.xml`` while it is parsed.

    Nothing is kept but the text. A tree of the XML takes many times its size, and a tool
    that lays the table out trusts how many columns a cell claims to cover.
    """

    def __init__(self, output: _Output) -> None:
        self._output = output
        self._deadline = _Deadline()
        self._elements = 0
        self._chars = 0
        self._depth = 0
        self._skipped_at = 0  # depth of the skipped element that is open
        self._in_text = False
        self._paragraphs: list[list[str]] = []  # a text box has some inside another one
        self._tables: list[_DocxTable] = []
        self._boxes = 0
        self._boxed: list[str] = []  # follows the paragraph that the text box is anchored in

    def read(self, part: IO[bytes]) -> None:
        parser = expat.ParserCreate(namespace_separator="}")
        parser.buffer_text = True
        parser.StartDoctypeDeclHandler = self._doctype
        parser.StartNamespaceDeclHandler = self._namespace
        parser.StartElementHandler = self._start
        parser.EndElementHandler = self._end
        parser.CharacterDataHandler = self._data
        size = 0
        while data := part.read(65_536):
            parser.Parse(data)
            size += len(data)
            if size - parser.CurrentByteIndex > DOCX_MAX_TAG_BYTES:
                raise LoaderError(f"DOCX has a tag of over {DOCX_MAX_TAG_BYTES} bytes")
        parser.Parse(b"", True)

    def _doctype(self, *_: Any) -> None:
        raise LoaderError("DOCX declares a document type")  # only an entity bomb needs one

    def _namespace(self, _prefix: str | None, uri: str | None) -> None:
        if uri and len(uri) > 1_000:  # the parser copies it into the name of every element
            raise LoaderError("DOCX has an overlong namespace")

    def _start(self, name: str, attributes: dict[str, str]) -> None:
        self._elements += 1
        self._depth += 1
        if self._elements > DOCX_MAX_ELEMENTS:
            raise LoaderError(f"DOCX has over {DOCX_MAX_ELEMENTS} XML elements")
        if self._depth > DOCX_MAX_DEPTH:
            raise LoaderError("DOCX is nested too deeply")
        if self._elements % 256 == 1:
            self._deadline.check()
        tag = _DOCX_TAGS.get(name)
        if tag is None or self._skipped_at:
            return
        if tag in _DOCX_SKIPPED:
            self._skipped_at = self._depth
        elif tag == "t":
            self._in_text = True
        elif tag == "p":
            self._paragraphs.append([])
        elif tag == "txbxContent":
            self._boxes += 1
        elif tag in _DOCX_SPACES:
            if self._paragraphs and _attribute(attributes, "type") not in ("page", "column"):
                self._paragraphs[-1].append(_DOCX_SPACES[tag])
        elif self._boxes:
            pass  # a table in a text box is read as the paragraphs of its cells
        elif tag == "tbl":
            if self._tables:  # what the cell says above the inner table comes first
                self._tables[-1].take_lines()
                self._end_row()
            self._tables.append(_DocxTable())
        elif self._tables:
            table = self._tables[-1]
            if tag == "gridBefore":
                table.column += _columns(attributes)
            elif tag == "gridSpan":
                table.span = max(1, _columns(attributes))
            elif tag == "vMerge":
                table.merge = _attribute(attributes, "val") or "continue"
                if table.merge == "restart":
                    table.merged.pop(table.column, None)

    def _end(self, name: str) -> None:
        self._depth -= 1
        if self._skipped_at:
            if self._depth < self._skipped_at:
                self._skipped_at = 0
            return
        tag = _DOCX_TAGS.get(name)
        if tag == "t":
            self._in_text = False
        elif tag == "p":
            self._end_paragraph()
        elif tag == "txbxContent":
            self._boxes -= 1
        elif self._boxes or not self._tables:
            pass
        elif tag == "tc":
            self._tables[-1].end_cell()
        elif tag == "tr":
            self._end_row()
            self._tables[-1].column = 0
        elif tag == "tbl":
            self._tables.pop()

    def _data(self, text: str) -> None:
        if self._in_text and self._paragraphs:
            self._chars += len(text)
            if self._chars > self._output.max_chars:
                raise TextTooLongError(self._output.max_chars)
            self._paragraphs[-1].append(text)

    def _end_paragraph(self) -> None:
        text = "".join(self._paragraphs.pop())
        if self._boxes:
            self._boxed.append(text)
            return
        for block in (text, *self._boxed):
            if not block.strip():
                continue
            if self._tables:
                self._tables[-1].lines.append(block)
            else:
                self._output.add(block)
        self._boxed.clear()

    def _end_row(self) -> None:
        if row := self._tables[-1].take_row():
            self._output.add(row)


def _attribute(attributes: dict[str, str], name: str) -> str | None:
    return next((value for key, value in attributes.items() if key.endswith("}" + name)), None)


def _columns(attributes: dict[str, str]) -> int:
    value = _attribute(attributes, "val") or ""
    return int(value) if value.isdecimal() and len(value) < 5 else 1


def load_docx(path: Path, *, max_chars: int, **_: Any) -> str:
    """Paragraphs and table rows in reading order, with tracked changes accepted."""
    check_docx_container(path.read_bytes())
    blocks = _Output(max_chars)
    with zipfile.ZipFile(path) as archive, archive.open("word/document.xml") as part:
        _DocxReader(blocks).read(part)
    return "\n\n".join(blocks.parts)


def _load_plain(path: Path, **_: Any) -> str:
    return _read_text(path, allow_windows=True)


LOADERS: dict[str, Callable[..., str]] = {
    ".txt": _load_plain,
    ".md": _load_plain,
    ".markdown": _load_plain,
    ".html": load_html,
    ".htm": load_html,
    ".csv": load_csv,
    ".json": load_json,
    ".pdf": load_pdf,
    ".docx": load_docx,
}

SUPPORTED_SUFFIXES = frozenset(LOADERS)


_UNSAFE_NAME_CHARS = re.compile(r"[\x00-\x1f\x7f/\\:*?\"<>|]+")


def safe_filename(name: str | None, *, max_length: int = 120) -> str:
    """A display-safe base name for an uploaded file (no paths or control characters)."""
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = _UNSAFE_NAME_CHARS.sub("_", base).strip(" .")
    if not base:
        return "upload.txt"
    stem, dot, suffix = base.rpartition(".")
    if dot and len(suffix) <= 10 and len(base) > max_length:
        return stem[: max_length - len(suffix) - 1] + "." + suffix
    return base[:max_length]


def sniff_upload(data: bytes, suffix: str) -> None:
    """Check that ``data`` really is the format ``suffix`` claims (content sniffing).

    The client's file name and Content-Type are never trusted: a PDF must carry
    the ``%PDF-`` header (allowed within the first 1024 bytes, as readers do), a
    DOCX must be a ZIP container that passes :func:`check_docx_container`, and
    the text formats are checked for binary content when they are decoded.
    """
    if suffix == ".pdf":
        if _PDF_MAGIC not in data[:1024]:
            raise LoaderError("not a PDF (no %PDF- header)")
    elif suffix == ".docx":
        if not data.startswith(_ZIP_MAGIC):
            raise LoaderError("not a DOCX (not a ZIP container)")
        check_docx_container(data)
    elif data.startswith((_PDF_MAGIC, _ZIP_MAGIC)):
        raise LoaderError(f"a PDF or ZIP file named {suffix}")


def extract_upload(
    data: bytes,
    filename: str,
    *,
    max_bytes: int,
    max_pdf_pages: int = 300,
    max_chars: int | None = None,
) -> str:
    """Extract text from uploaded bytes with the same loaders as files on disk.

    The bytes are sniffed first (:func:`sniff_upload`), then written to a private
    temporary directory under a fixed name (never the client's filename), so an
    upload can't choose where it is written.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in LOADERS:
        raise LoaderError(f"unsupported file type {suffix!r}")
    if len(data) > max_bytes:
        raise LoaderError(f"{len(data)} bytes exceeds the {max_bytes}-byte limit")
    sniff_upload(data, suffix)
    with tempfile.TemporaryDirectory(prefix="scrag-upload-") as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        return extract_text(
            path, max_bytes=max_bytes, max_pdf_pages=max_pdf_pages, max_chars=max_chars
        )


def extract_text(
    path: Path, *, max_bytes: int, max_pdf_pages: int = 300, max_chars: int | None = None
) -> str:
    """Extract text from ``path`` or raise :class:`LoaderError`.

    Text over ``max_chars`` (by default ``MAX_CHARS_PER_BYTE`` times ``max_bytes``) is
    refused with :class:`TextTooLongError`.
    """
    suffix = path.suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise LoaderError(f"unsupported file type {path.suffix!r}")
    size = path.stat().st_size
    if size > max_bytes:
        raise LoaderError(f"{size} bytes exceeds the {max_bytes}-byte limit")
    if max_chars is None:
        max_chars = max_bytes * MAX_CHARS_PER_BYTE
    try:
        text = storable_text(loader(path, max_pdf_pages=max_pdf_pages, max_chars=max_chars))
    except LoaderError:
        raise
    except RecursionError as exc:  # e.g. [[[[...]]]] nested thousands deep
        raise LoaderError(f"{suffix} file is nested too deeply") from exc
    except Exception as exc:  # a malformed file can raise anything
        raise LoaderError(f"unreadable {suffix} file ({type(exc).__name__})") from exc
    # Normalize line endings so a document hashes (and chunks) identically on
    # Windows checkouts (CRLF) and Linux builds (LF).
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) > max_chars:
        raise TextTooLongError(max_chars)
    return text
