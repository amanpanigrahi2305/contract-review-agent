import itertools

import pytest

from app.ingest.chunking import chunk_document
from app.ingest.text import Document, IngestError, Page, extract_document, read_txt
from app.ingest.tokens import count_tokens
from tests.helpers import SAMPLE_CONTRACT, make_pdf


def test_txt_decodes_and_cleans_line_endings() -> None:
    doc = read_txt(b"Hello\r\nworld, this is a long enough contract text\x07 for the check.")
    assert doc.text == "Hello\nworld, this is a long enough contract text for the check."
    assert doc.source_type == "txt"
    assert doc.pages == [Page(1, 0, len(doc.text))]


def test_txt_form_feeds_become_pages() -> None:
    text = "Page one has enough words in it.\fPage two also has words in it."
    doc = read_txt(text.encode())
    assert [p.number for p in doc.pages] == [1, 2]
    assert doc.page_at(0) == 1
    assert doc.page_at(text.index("Page two")) == 2


def test_txt_with_nul_bytes_is_rejected() -> None:
    with pytest.raises(IngestError, match="binary"):
        read_txt(b"abc\x00def" * 20)


def test_pdf_page_map() -> None:
    data = make_pdf(["First page about governing law.", "Second page about assignment."])
    doc = extract_document(data, "c.pdf")
    assert doc.source_type == "pdf"
    assert len(doc.pages) == 2
    p1, p2 = doc.pages
    assert "governing law" in doc.text[p1.start : p1.end]
    assert "assignment" in doc.text[p2.start : p2.end]
    assert doc.page_at(doc.text.index("assignment")) == 2
    assert doc.page_at(doc.text.index("governing")) == 1


def test_bad_pdf_gives_clear_error() -> None:
    with pytest.raises(IngestError, match="Could not read this PDF"):
        extract_document(b"%PDF-1.4\n garbage garbage", "broken.pdf")


def test_pdf_without_text_is_rejected() -> None:
    with pytest.raises(IngestError, match="no extractable text"):
        extract_document(make_pdf([""]), "scan.pdf")


def test_fake_pdf_name_and_unknown_type() -> None:
    with pytest.raises(IngestError, match="not a PDF"):
        extract_document(b"just text pretending to be a pdf", "x.pdf")
    with pytest.raises(IngestError, match="Unsupported"):
        extract_document(b"MZ\x90\x00", "x.exe")


def test_chunks_are_exact_slices_and_follow_sections() -> None:
    doc = read_txt(SAMPLE_CONTRACT.encode())
    chunks = chunk_document(doc, max_tokens=80, overlap_tokens=20)
    assert len(chunks) >= 4
    for c in chunks:
        assert doc.text[c.start : c.end] == c.text
        assert c.n_tokens == count_tokens(c.text)
    gov = next(c for c in chunks if "laws of the" in c.text)
    assert gov.heading is not None and "GOVERNING LAW" in gov.heading
    # every part of the text is covered by some chunk
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    for i, ch in enumerate(doc.text):
        if not ch.isspace():
            assert i in covered


def test_long_section_is_split_with_overlap() -> None:
    sentences = [f"Sentence number {i} says the supplier shall deliver goods." for i in range(80)]
    doc = Document("SECTION 1 DELIVERY\n\n" + " ".join(sentences), "txt")
    chunks = chunk_document(doc, max_tokens=100, overlap_tokens=30)
    assert len(chunks) > 3
    assert all(c.n_tokens <= 140 for c in chunks)
    for a, b in itertools.pairwise(chunks):
        assert b.start < a.end, "consecutive chunks of one section should overlap"


def test_chunk_pages_from_pdf() -> None:
    page1 = "\n".join(f"1.{i} Clause text line {i} about delivery terms." for i in range(30))
    page2 = "\n".join(f"2.{i} Clause text line {i} about payment terms." for i in range(30))
    doc = extract_document(make_pdf([page1, page2]), "c.pdf")
    chunks = chunk_document(doc, max_tokens=120, overlap_tokens=20)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2
