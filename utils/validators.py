"""Security and input validation utilities for uploaded datasets."""

from pathlib import Path
from typing import Tuple

from config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES, MAX_FILE_SIZE_MB


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal characters and normalize filename."""
    safe_name = Path(filename).name.strip()
    # Replace potentially problematic characters while preserving extension
    cleaned = "".join(
        ch if (ch.isalnum() or ch in "._- ") else "_" for ch in safe_name
    )
    return cleaned or "uploaded_dataset"


def validate_uploaded_file(
    filename: str, size_bytes: int
) -> Tuple[bool, str]:
    """Validate uploaded file extension, emptiness, and size limit.

    Returns:
        Tuple of (is_valid, error_or_ok_message)
    """
    if not filename:
        return False, "Empty filename provided."

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        return (
            False,
            f"Unsupported file type '{ext}'. Allowed formats: {allowed}.",
        )

    if size_bytes <= 0:
        return False, f"File '{filename}' is empty (0 bytes)."

    if size_bytes > MAX_FILE_SIZE_BYTES:
        return (
            False,
            f"File '{filename}' exceeds the {MAX_FILE_SIZE_MB} MB limit.",
        )

    return True, "Valid"
