"""Load MinerU-extracted Markdown and JSON into a unified paper format."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .utils import DATA_DIR, slugify


Paper = dict[str, Any]
Section = dict[str, str]


TEXT_KEYS = {
    "text",
    "content",
    "paragraph",
    "para_text",
    "block_text",
    "line_text",
    "markdown",
    "md",
}
TITLE_KEYS = {"title", "paper_title", "doc_title", "document_title"}
SECTION_KEYS = {"section", "section_title", "heading", "header"}


def load_mineru_papers(data_dir: str | Path = DATA_DIR) -> list[Paper]:
    """Load all .json and .md files from a MinerU extraction directory."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"MinerU data directory does not exist: {root}")

    papers: list[Paper] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() == ".json":
            papers.append(load_json_paper(path))
        elif path.suffix.lower() in {".md", ".markdown"}:
            papers.append(load_markdown_paper(path))
    return papers


def load_json_paper(path: str | Path) -> Paper:
    """Parse a MinerU-like JSON file into the unified paper shape."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as f:
        data = json.load(f)

    title = _extract_title(data) or source.stem
    sections = _extract_sections_from_json(data)
    if not sections:
        fallback_text = _collect_text(data)
        sections = [{"section_title": "Unknown", "text": fallback_text}] if fallback_text else []

    return {
        "paper_id": slugify(source.stem),
        "paper_title": title,
        "source_file": str(source),
        "sections": _merge_small_sections(sections),
    }


def load_markdown_paper(path: str | Path) -> Paper:
    """Load a Markdown extraction and split it by headings."""
    source = Path(path)
    text = source.read_text(encoding="utf-8", errors="ignore")
    sections = _split_markdown_sections(text)
    title = _markdown_title(text) or source.stem

    return {
        "paper_id": slugify(source.stem),
        "paper_title": title,
        "source_file": str(source),
        "sections": sections,
    }


def _extract_title(data: Any) -> str | None:
    if isinstance(data, dict):
        for key, value in data.items():
            if key.lower() in TITLE_KEYS and isinstance(value, str) and value.strip():
                return value.strip()
        for value in data.values():
            found = _extract_title(value)
            if found:
                return found
    elif isinstance(data, list):
        for item in data:
            found = _extract_title(item)
            if found:
                return found
    return None


def _extract_sections_from_json(data: Any) -> list[Section]:
    sections: list[Section] = []

    def walk(node: Any, current_section: str = "Unknown") -> None:
        if isinstance(node, dict):
            section_title = _section_title_from_dict(node) or current_section
            text = _text_from_dict(node)
            if text:
                sections.append({"section_title": section_title, "text": text})

            for key, value in node.items():
                if key.lower() in TEXT_KEYS:
                    continue
                walk(value, section_title)
        elif isinstance(node, list):
            for item in node:
                walk(item, current_section)

    walk(data)
    return _dedupe_sections(sections)


def _section_title_from_dict(node: dict[str, Any]) -> str | None:
    for key, value in node.items():
        lowered = key.lower()
        if lowered in SECTION_KEYS and isinstance(value, str) and value.strip():
            return value.strip()
        if lowered in {"type", "category"} and isinstance(value, str):
            if value.lower() in {"title", "heading", "section"}:
                text = _text_from_dict(node)
                if text and len(text) < 160:
                    return text
    return None


def _text_from_dict(node: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, value in node.items():
        if key.lower() in TEXT_KEYS and isinstance(value, str):
            parts.append(value)
        elif key.lower() in TEXT_KEYS and isinstance(value, list):
            parts.extend(str(item) for item in value if isinstance(item, str))
    return "\n".join(part.strip() for part in parts if part and part.strip())


def _collect_text(data: Any) -> str:
    parts: list[str] = []
    if isinstance(data, dict):
        for key, value in data.items():
            if key.lower() in TEXT_KEYS and isinstance(value, str):
                parts.append(value)
            else:
                nested = _collect_text(value)
                if nested:
                    parts.append(nested)
    elif isinstance(data, list):
        for item in data:
            nested = _collect_text(item)
            if nested:
                parts.append(nested)
    return "\n".join(parts)


def _split_markdown_sections(text: str) -> list[Section]:
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
    matches = list(heading_pattern.finditer(text))
    if not matches:
        return [{"section_title": "Document", "text": text.strip()}] if text.strip() else []

    sections: list[Section] = []
    preface = text[: matches[0].start()].strip()
    if preface:
        sections.append({"section_title": "Preface", "text": preface})

    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        title = match.group(2).strip()
        body = text[start:end].strip()
        if body:
            sections.append({"section_title": title, "text": body})
    return sections


def _markdown_title(text: str) -> str | None:
    match = re.search(r"^#\s+(.+?)\s*$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def _dedupe_sections(sections: list[Section]) -> list[Section]:
    seen: set[tuple[str, str]] = set()
    result: list[Section] = []
    for section in sections:
        title = section.get("section_title", "Unknown").strip() or "Unknown"
        text = section.get("text", "").strip()
        key = (title, text)
        if text and key not in seen:
            seen.add(key)
            result.append({"section_title": title, "text": text})
    return result


def _merge_small_sections(sections: list[Section]) -> list[Section]:
    """Avoid many tiny JSON fragments when a source stores lines as blocks."""
    merged: list[Section] = []
    for section in sections:
        if merged and section["section_title"] == merged[-1]["section_title"]:
            merged[-1]["text"] = f"{merged[-1]['text']}\n{section['text']}"
        else:
            merged.append(section.copy())
    return merged


if __name__ == "__main__":
    loaded = load_mineru_papers()
    print(f"Loaded {len(loaded)} papers")
    for paper in loaded:
        print(f"- {paper['paper_title']} ({len(paper['sections'])} sections)")
