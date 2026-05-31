"""Load raw documents from files or plain text into a standard list of strings."""

from pathlib import Path


def load_text_file(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_directory(directory: str | Path, extension: str = ".txt") -> list[dict]:
    """Return a list of {source, text} dicts for every matching file in a directory."""
    docs = []
    for file in Path(directory).glob(f"**/*{extension}"):
        docs.append({"source": str(file), "text": file.read_text(encoding="utf-8")})
    return docs


def load_plain_text(text: str, source: str = "inline") -> list[dict]:
    return [{"source": source, "text": text}]
