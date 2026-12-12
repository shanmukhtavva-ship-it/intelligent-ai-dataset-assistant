"""Multi-format dataset loader and cleaner for CSV, JSON, PDF, and TXT files."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import pymupdf
import pandas as pd
from langchain_core.documents import Document

from utils.logger import get_logger
from utils.validators import sanitize_filename, validate_uploaded_file

logger = get_logger(__name__)


@dataclass
class IngestionStats:
    """Tracks cleaning and extraction metrics for an ingested dataset."""

    filename: str
    file_type: str
    raw_records: int
    cleaned_records: int
    duplicates_removed: int
    empty_removed: int


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters."""
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _flatten_json_item(item: Any, prefix: str = "") -> str:
    """Convert nested dict/list JSON item into readable key-value lines."""
    lines: List[str] = []
    if isinstance(item, dict):
        for key, value in item.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                nested = _flatten_json_item(value, full_key)
                if nested:
                    lines.append(nested)
            elif value is not None and str(value).strip() != "":
                lines.append(f"{full_key}: {str(value).strip()}")
    elif isinstance(item, list):
        for idx, element in enumerate(item):
            nested = _flatten_json_item(element, f"{prefix}[{idx}]")
            if nested:
                lines.append(nested)
    else:
        val = str(item).strip()
        if val:
            lines.append(f"{prefix}: {val}" if prefix else val)
    return "\n".join(lines)


class DatasetLoader:
    """Loads, validates, and cleans CSV, JSON, PDF, and TXT datasets."""

    def load_file(
        self, file_path: Union[str, Path]
    ) -> Tuple[List[Document], IngestionStats]:
        """Load a dataset from disk and return cleaned LangChain Documents."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        size_bytes = path.stat().st_size
        is_valid, msg = validate_uploaded_file(path.name, size_bytes)
        if not is_valid:
            raise ValueError(msg)

        ext = path.suffix.lower()
        safe_name = sanitize_filename(path.name)

        if ext == ".csv":
            return self._load_csv(path, safe_name)
        if ext == ".json":
            return self._load_json(path, safe_name)
        if ext == ".pdf":
            return self._load_pdf(path, safe_name)
        if ext == ".txt":
            return self._load_txt(path, safe_name)

        raise ValueError(f"Unsupported file extension: {ext}")

    def _clean_dataframe(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, int, int, int]:
        """Clean missing rows/columns, strip strings, and drop duplicates."""
        raw_count = len(df)
        df = df.dropna(axis=1, how="all").copy()

        # Strip whitespace in string/object columns and convert blanks to NA
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
            df[col] = df[col].replace(r"^\s*$", pd.NA, regex=True)

        before_empty = len(df)
        df = df.dropna(how="all")
        empty_removed = before_empty - len(df)

        before_dup = len(df)
        df = df.drop_duplicates()
        duplicates_removed = before_dup - len(df)

        return df.reset_index(drop=True), raw_count, empty_removed, duplicates_removed

    def _row_to_text(self, row: pd.Series) -> str:
        """Format a cleaned DataFrame row into a structured searchable text block."""
        parts: List[str] = []
        for col, val in row.items():
            if pd.notna(val) and str(val).strip():
                clean_col = str(col).replace("_", " ").strip()
                parts.append(f"{clean_col}: {str(val).strip()}")
        return "\n".join(parts)

    def _load_csv(
        self, path: Path, source_name: str
    ) -> Tuple[List[Document], IngestionStats]:
        """Load and clean CSV dataset using Pandas."""
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")

        df, raw_count, empty_removed, duplicates_removed = self._clean_dataframe(df)

        docs: List[Document] = []
        for idx, row in df.iterrows():
            text = self._row_to_text(row)
            if not text:
                continue
            metadata: Dict[str, Any] = {
                "source": source_name,
                "file_type": "csv",
                "record_id": int(idx) + 1,
            }
            if "category" in df.columns and pd.notna(row.get("category")):
                metadata["category"] = str(row["category"])
            docs.append(Document(page_content=text, metadata=metadata))

        stats = IngestionStats(
            filename=source_name,
            file_type="csv",
            raw_records=raw_count,
            cleaned_records=len(docs),
            duplicates_removed=duplicates_removed,
            empty_removed=empty_removed,
        )
        logger.info("Loaded CSV %s: %s", source_name, stats)
        return docs, stats

    def _load_json(
        self, path: Path, source_name: str
    ) -> Tuple[List[Document], IngestionStats]:
        """Load and clean JSON dataset (supports list of objects or nested dicts)."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Unwrap common wrapper objects like {"records": [...]} or {"faqs": [...]}
        if isinstance(data, dict):
            list_values = [v for v in data.values() if isinstance(v, list)]
            if len(data) == 1 and list_values:
                data = list_values[0]
            elif any(isinstance(v, list) for v in data.values()):
                # Flatten top-level dict with sections/lists
                records: List[Dict[str, Any]] = []
                for section, content in data.items():
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict):
                                records.append({"section": section, **item})
                            else:
                                records.append({"section": section, "content": item})
                    else:
                        records.append({"section": section, "content": content})
                data = records
            else:
                data = [data]

        if not isinstance(data, list):
            data = [{"content": str(data)}]

        raw_count = len(data)
        seen_texts = set()
        docs: List[Document] = []
        empty_removed = 0
        duplicates_removed = 0

        for idx, item in enumerate(data):
            text = _clean_text(_flatten_json_item(item))
            if not text:
                empty_removed += 1
                continue
            if text in seen_texts:
                duplicates_removed += 1
                continue
            seen_texts.add(text)

            metadata: Dict[str, Any] = {
                "source": source_name,
                "file_type": "json",
                "record_id": idx + 1,
            }
            if isinstance(item, dict) and item.get("category"):
                metadata["category"] = str(item["category"])
            elif isinstance(item, dict) and item.get("section"):
                metadata["category"] = str(item["section"])

            docs.append(Document(page_content=text, metadata=metadata))

        stats = IngestionStats(
            filename=source_name,
            file_type="json",
            raw_records=raw_count,
            cleaned_records=len(docs),
            duplicates_removed=duplicates_removed,
            empty_removed=empty_removed,
        )
        logger.info("Loaded JSON %s: %s", source_name, stats)
        return docs, stats

    def _load_pdf(
        self, path: Path, source_name: str
    ) -> Tuple[List[Document], IngestionStats]:
        """Extract and clean page-level text from PDF using PyMuPDF."""
        docs: List[Document] = []
        seen_pages = set()
        empty_removed = 0
        duplicates_removed = 0

        with pymupdf.open(path) as pdf_doc:
            raw_pages = len(pdf_doc)
            for page_num, page in enumerate(pdf_doc, start=1):
                raw_text = page.get_text("text")
                cleaned = _clean_text(raw_text)
                if not cleaned:
                    empty_removed += 1
                    continue
                if cleaned in seen_pages:
                    duplicates_removed += 1
                    continue
                seen_pages.add(cleaned)

                docs.append(
                    Document(
                        page_content=cleaned,
                        metadata={
                            "source": source_name,
                            "file_type": "pdf",
                            "page": page_num,
                            "record_id": page_num,
                        },
                    )
                )

        stats = IngestionStats(
            filename=source_name,
            file_type="pdf",
            raw_records=raw_pages,
            cleaned_records=len(docs),
            duplicates_removed=duplicates_removed,
            empty_removed=empty_removed,
        )
        logger.info("Loaded PDF %s: %s", source_name, stats)
        return docs, stats

    def _load_txt(
        self, path: Path, source_name: str
    ) -> Tuple[List[Document], IngestionStats]:
        """Load and clean plain-text document."""
        try:
            raw_text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raw_text = path.read_text(encoding="latin-1")

        # Split by double-newlines (paragraphs/sections) to deduplicate cleanly
        paragraphs = [p for p in re.split(r"\n\s*\n", raw_text)]
        raw_count = len(paragraphs)
        seen = set()
        docs: List[Document] = []
        empty_removed = 0
        duplicates_removed = 0

        for idx, para in enumerate(paragraphs, start=1):
            cleaned = _clean_text(para)
            if not cleaned:
                empty_removed += 1
                continue
            if cleaned in seen:
                duplicates_removed += 1
                continue
            seen.add(cleaned)
            docs.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source": source_name,
                        "file_type": "txt",
                        "record_id": idx,
                    },
                )
            )

        stats = IngestionStats(
            filename=source_name,
            file_type="txt",
            raw_records=raw_count,
            cleaned_records=len(docs),
            duplicates_removed=duplicates_removed,
            empty_removed=empty_removed,
        )
        logger.info("Loaded TXT %s: %s", source_name, stats)
        return docs, stats


def load_multiple_files(
    file_paths: List[Union[str, Path]],
) -> Tuple[List[Document], List[IngestionStats]]:
    """Load and combine cleaned documents from multiple dataset files."""
    loader = DatasetLoader()
    all_docs: List[Document] = []
    all_stats: List[IngestionStats] = []

    for fp in file_paths:
        docs, stats = loader.load_file(fp)
        all_docs.extend(docs)
        all_stats.append(stats)

    return all_docs, all_stats
