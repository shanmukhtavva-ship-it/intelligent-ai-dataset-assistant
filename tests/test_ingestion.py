"""Unit tests for multi-format dataset ingestion, cleaning, chunking, and validation."""

import json
from pathlib import Path

import pymupdf
import pytest

from ingestion.chunker import DocumentChunker
from ingestion.loader import DatasetLoader
from utils.validators import sanitize_filename, validate_uploaded_file


def test_file_validator_accepts_valid_and_rejects_invalid():
    ok, _ = validate_uploaded_file("faq.csv", 1024)
    assert ok is True

    bad_ext, msg_ext = validate_uploaded_file("malware.exe", 500)
    assert bad_ext is False
    assert "Unsupported file type" in msg_ext

    empty_ok, msg_empty = validate_uploaded_file("empty.txt", 0)
    assert empty_ok is False
    assert "empty" in msg_empty.lower()

    big_ok, msg_big = validate_uploaded_file("huge.pdf", 30 * 1024 * 1024)
    assert big_ok is False
    assert "limit" in msg_big.lower()


def test_sanitize_filename_strips_traversal():
    assert sanitize_filename("../../etc/passwd.csv") == "passwd.csv"


def test_csv_cleans_duplicates_and_empty_rows(tmp_path: Path):
    csv_path = tmp_path / "dirty.csv"
    csv_path.write_text(
        "question,answer\n"
        "What is fee?,INR 95000\n"
        "What is fee?,INR 95000\n"
        "   ,   \n"
        "Hostel curfew?,10:00 PM\n",
        encoding="utf-8",
    )

    loader = DatasetLoader()
    docs, stats = loader.load_file(csv_path)

    assert stats.raw_records == 4
    assert stats.empty_removed == 1
    assert stats.duplicates_removed == 1
    assert stats.cleaned_records == 2
    assert len(docs) == 2


def test_json_pdf_txt_loading_and_chunking(tmp_path: Path):
    json_path = tmp_path / "policies.json"
    json_path.write_text(
        json.dumps([{"category": "Grading", "rule": "Pass mark is 40%."}]),
        encoding="utf-8",
    )

    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Library opens at 8 AM.\n\nLabs close at 6:30 PM.", encoding="utf-8")

    pdf_path = tmp_path / "brochure.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((50, 60), "Horizon University BCA AI & Data Science Program.")
    pdf.save(str(pdf_path))
    pdf.close()

    loader = DatasetLoader()
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)

    for p, expected_type in [(json_path, "json"), (txt_path, "txt"), (pdf_path, "pdf")]:
        docs, stats = loader.load_file(p)
        assert stats.cleaned_records >= 1
        assert docs[0].metadata["file_type"] == expected_type
        chunks = chunker.chunk_documents(docs)
        assert len(chunks) >= 1
        assert "chunk_id" in chunks[0].metadata
