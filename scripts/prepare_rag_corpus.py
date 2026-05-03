#!/usr/bin/env python3
"""Prepare clean RAG corpus files from MinerU outputs.

The RAG pipeline reads Markdown/JSON files from data/mineru by default. MinerU
batch output usually stores each paper under data/mineru_output/<paper_id>/ with
the main markdown at extracted/full.md or full.md. This script copies those
full.md files into data/mineru/<paper_id>.md and writes a manifest.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "mineru_output"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "mineru"
MANIFEST_NAME = "rag_corpus_manifest.json"


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_paper_id(value: str) -> str:
    """Make a filesystem-friendly paper id while preserving readability."""
    value = value.strip()
    value = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff._-]+", "_", value)
    return value.strip("._-") or "paper"


def infer_paper_id(full_md_path: Path, input_dir: Path) -> str:
    """Infer paper id from the first folder below data/mineru_output."""
    relative = full_md_path.relative_to(input_dir)
    if len(relative.parts) >= 2:
        return sanitize_paper_id(relative.parts[0])
    return sanitize_paper_id(full_md_path.stem)


def find_full_markdown_files(input_dir: Path) -> list[Path]:
    """Find MinerU full.md files."""
    return sorted(path for path in input_dir.rglob("full.md") if path.is_file())


def unique_destination(output_dir: Path, paper_id: str, used_ids: set[str]) -> tuple[str, Path]:
    """Return a non-conflicting paper id and destination path."""
    candidate = paper_id
    counter = 2
    while candidate in used_ids or (output_dir / f"{candidate}.md").exists():
        candidate = f"{paper_id}_{counter}"
        counter += 1
    used_ids.add(candidate)
    return candidate, output_dir / f"{candidate}.md"


def write_json(path: Path, data: object) -> None:
    """Write pretty JSON."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    """Copy full.md files into a clean RAG corpus directory."""
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_dir.exists():
        raise SystemExit(f"input directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    full_md_files = find_full_markdown_files(input_dir)
    if args.limit is not None:
        full_md_files = full_md_files[: args.limit]

    print(f"Found {len(full_md_files)} full.md file(s) under {input_dir}", flush=True)
    if args.dry_run:
        print("Dry run enabled. No files will be copied.", flush=True)

    used_ids: set[str] = set()
    manifest = []

    for index, source in enumerate(full_md_files, start=1):
        paper_id = infer_paper_id(source, input_dir)
        final_paper_id, destination = unique_destination(output_dir, paper_id, used_ids)

        print(f"[{index}/{len(full_md_files)}] {paper_id}", flush=True)
        print(f"  source: {source}", flush=True)
        print(f"  target: {destination}", flush=True)

        status = "dry_run"
        if not args.dry_run:
            if destination.exists() and not args.overwrite:
                status = "skipped"
                print("  already exists; skipping. Use --overwrite to replace.", flush=True)
            else:
                shutil.copy2(source, destination)
                status = "copied"
                print("  copied", flush=True)

        manifest.append(
            {
                "paper_id": final_paper_id,
                "source_full_md": str(source),
                "target_markdown": str(destination),
                "status": status,
                "timestamp": utc_now(),
            }
        )

    if not args.dry_run:
        write_json(output_dir / MANIFEST_NAME, manifest)
        print(f"\nManifest written: {output_dir / MANIFEST_NAME}", flush=True)
    else:
        print("\nManifest not written in dry-run mode.", flush=True)

    copied = sum(1 for item in manifest if item["status"] == "copied")
    skipped = sum(1 for item in manifest if item["status"] == "skipped")
    print(f"Done. copied={copied}, skipped={skipped}, dry_run={args.dry_run}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    parser = argparse.ArgumentParser(description="Copy MinerU full.md outputs into data/mineru for RAG.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="MinerU batch output directory.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Clean RAG corpus directory.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing target markdown files.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N full.md files.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned copies without writing files.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
