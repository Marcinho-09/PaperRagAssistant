#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch PDF -> MinerU v4 extraction orchestrator.

This script scans local PDF papers, uploads them to MinerU official v4 API,
polls extraction results, downloads artifacts, and writes structured log/index
files for later RAG ingestion.

Workflow per paper:
1. POST /file-urls/batch
2. PUT file to returned presigned file_url
3. GET /extract-results/batch/{batch_id} until done
4. Download full_zip_url if present
5. Extract zip and detect useful outputs
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "paper"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "mineru_output"

DEFAULT_MINERU_BASE_URL = "https://mineru.net/api/v4"

LOG_FILENAME = "extraction_log.json"
INDEX_FILENAME = "extraction_index.json"
PREVIEW_CHARS = 3000


@dataclass
class ExtractionLogEntry:
    paper_id: str
    pdf_path: str
    output_dir: str
    backend: str
    status: str
    attempt_count: int
    useful_files_found: bool
    stdout_preview: str
    stderr_preview: str
    error_message: str
    timestamp: str


@dataclass
class ExtractionIndexEntry:
    paper_id: str
    pdf_path: str
    output_dir: str
    markdown_files: list[str]
    json_files: list[str]
    asset_dirs: list[str]
    status: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_paper_id(stem: str) -> str:
    import re

    cleaned = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff._-]+", "_", stem.strip())
    return cleaned.strip("._-") or "paper"


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    if not text:
        return ""
    return text[-limit:]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def discover_pdfs(input_dir: Path, limit: int | None) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")
    pdfs = sorted(path for path in input_dir.rglob("*.pdf") if path.is_file())
    return pdfs[:limit] if limit is not None else pdfs


def detect_outputs(output_dir: Path) -> dict[str, list[Path]]:
    if not output_dir.exists():
        return {"markdown_files": [], "json_files": [], "asset_dirs": []}

    markdown_files = sorted(
        path
        for path in output_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".markdown"}
    )
    json_files = sorted(path for path in output_dir.rglob("*.json") if path.is_file())

    asset_dir_names = {
        "images",
        "image",
        "assets",
        "figures",
        "tables",
        "extracted",
        "media",
    }
    asset_suffixes = {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".svg",
        ".html",
        ".csv",
        ".txt",
    }

    asset_dirs: set[Path] = set()
    for path in output_dir.rglob("*"):
        if path.is_dir() and path.name.lower() in asset_dir_names:
            asset_dirs.add(path)
        elif path.is_file() and path.suffix.lower() in asset_suffixes:
            asset_dirs.add(path.parent)

    return {
        "markdown_files": markdown_files,
        "json_files": json_files,
        "asset_dirs": sorted(asset_dirs),
    }


def has_useful_outputs(output_dir: Path) -> bool:
    outputs = detect_outputs(output_dir)
    return bool(outputs["markdown_files"] or outputs["json_files"] or outputs["asset_dirs"])


def build_index_entry(paper_id: str, pdf_path: Path, output_dir: Path, status: str) -> ExtractionIndexEntry:
    outputs = detect_outputs(output_dir)
    return ExtractionIndexEntry(
        paper_id=paper_id,
        pdf_path=str(pdf_path),
        output_dir=str(output_dir),
        markdown_files=[str(path) for path in outputs["markdown_files"]],
        json_files=[str(path) for path in outputs["json_files"]],
        asset_dirs=[str(path) for path in outputs["asset_dirs"]],
        status=status,
    )


def load_existing_log(output_root: Path) -> list[dict[str, Any]]:
    path = output_root / LOG_FILENAME
    if not path.exists():
        return []
    try:
        data = read_json(path)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def cloud_config_from_env() -> dict[str, str]:
    token = os.environ.get("MINERU_TOKEN", "").strip()
    base_url = os.environ.get("MINERU_BASE_URL", DEFAULT_MINERU_BASE_URL).strip().rstrip("/")

    if not token:
        raise RuntimeError("MINERU_TOKEN is required for cloud backend")

    return {
        "token": token,
        "base_url": base_url,
    }


def get_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "*/*",
    }


def request_upload_url(
    *,
    pdf_path: Path,
    paper_id: str,
    base_url: str,
    token: str,
    model_version: str,
    language: str,
    enable_table: bool,
    enable_formula: bool,
    is_ocr: bool,
    page_ranges: str | None,
    timeout: int,
) -> dict[str, Any]:
    """
    Step 1: POST /file-urls/batch
    Only send lightweight file metadata, not the file content itself.
    """
    payload: dict[str, Any] = {
        "files": [
            {
                "name": pdf_path.name,
                "data_id": paper_id,
            }
        ],
        "model_version": model_version,
        "language": language,
        "enable_table": enable_table,
        "enable_formula": enable_formula,
    }

    if is_ocr:
        payload["files"][0]["is_ocr"] = True
    if page_ranges:
        payload["files"][0]["page_ranges"] = page_ranges

    resp = requests.post(
        f"{base_url}/file-urls/batch",
        headers=get_headers(token),
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()

    if data.get("code") != 0:
        raise RuntimeError(f"request_upload_url failed: {data.get('msg', 'unknown error')}")

    return data


def upload_file_to_presigned_url(
    *,
    pdf_path: Path,
    file_url: str,
    timeout: int,
) -> None:
    """
    Step 2: PUT the PDF binary to the presigned URL.
    """
    with pdf_path.open("rb") as f:
        resp = requests.put(file_url, data=f, timeout=timeout)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"upload_file_to_presigned_url failed: HTTP {resp.status_code}")


def poll_batch_result(
    *,
    batch_id: str,
    base_url: str,
    token: str,
    timeout: int,
    interval: int,
) -> dict[str, Any]:
    """
    Step 3: Poll GET /extract-results/batch/{batch_id} until done/failed/timeout.
    """
    start = time.time()
    latest = None

    while time.time() - start < timeout:
        resp = requests.get(
            f"{base_url}/extract-results/batch/{batch_id}",
            headers=get_headers(token),
            timeout=60,
        )
        resp.raise_for_status()
        poll_json = resp.json()

        if poll_json.get("code") != 0:
            raise RuntimeError(f"poll_batch_result failed: {poll_json.get('msg', 'unknown error')}")

        latest = poll_json
        batch_data = poll_json.get("data", {})
        extract_result = batch_data.get("extract_result") or []

        if extract_result:
            item = extract_result[0]
            state = item.get("state")

            if state == "done":
                return poll_json

            if state == "failed":
                raise RuntimeError(f"MinerU task failed: {item.get('err_msg', 'unknown error')}")

        time.sleep(interval)

    if latest is not None:
        raise TimeoutError(f"poll_batch_result timed out. latest={json.dumps(latest, ensure_ascii=False)[:1000]}")
    raise TimeoutError("poll_batch_result timed out with no valid response")


def download_file(url: str, path: Path, timeout: int) -> None:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    path.write_bytes(resp.content)


def extract_zip(zip_path: Path, output_dir: Path) -> Path:
    extract_dir = output_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def save_cloud_outputs(
    *,
    output_dir: Path,
    submit_response: dict[str, Any],
    poll_response: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    """
    Save JSON responses and download extraction artifacts if available.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    write_json(output_dir / "submit_response.json", submit_response)
    write_json(output_dir / "task_result.json", poll_response)

    batch_data = poll_response.get("data", {})
    extract_result = batch_data.get("extract_result") or []

    info: dict[str, Any] = {
        "full_zip_url": None,
        "extract_dir": None,
    }

    if extract_result:
        item = extract_result[0]

        if item.get("full_zip_url"):
            full_zip_url = item["full_zip_url"]
            zip_path = output_dir / "result.zip"
            (output_dir / "full_zip_url.txt").write_text(full_zip_url + "\n", encoding="utf-8")
            download_file(full_zip_url, zip_path, timeout=timeout)
            extract_dir = extract_zip(zip_path, output_dir)
            info["full_zip_url"] = full_zip_url
            info["extract_dir"] = str(extract_dir)

    return info


def run_cloud_backend_v4(
    *,
    pdf_path: Path,
    output_dir: Path,
    paper_id: str,
    timeout: int | None,
    language: str,
    model_version: str,
    enable_table: bool,
    enable_formula: bool,
    is_ocr: bool,
    page_ranges: str | None,
    poll_interval: int,
) -> tuple[int, str, str]:
    """
    Run MinerU official v4 file upload flow:
    1) request upload URL
    2) upload file
    3) poll batch result
    4) download/extract artifacts
    """
    config = cloud_config_from_env()
    token = config["token"]
    base_url = config["base_url"]
    timeout = timeout or 600

    debug_lines: list[str] = []
    try:
        submit_response = request_upload_url(
            pdf_path=pdf_path,
            paper_id=paper_id,
            base_url=base_url,
            token=token,
            model_version=model_version,
            language=language,
            enable_table=enable_table,
            enable_formula=enable_formula,
            is_ocr=is_ocr,
            page_ranges=page_ranges,
            timeout=timeout,
        )
        debug_lines.append(f"requested upload url from {base_url}/file-urls/batch")

        data = submit_response.get("data", {})
        batch_id = data.get("batch_id")
        file_urls = data.get("file_urls") or []

        if not batch_id:
            raise RuntimeError("batch_id missing in upload-url response")
        if not file_urls:
            raise RuntimeError("file_urls missing in upload-url response")

        file_url = file_urls[0]
        debug_lines.append(f"batch_id={batch_id}")
        debug_lines.append("uploading file to presigned url")

        upload_file_to_presigned_url(
            pdf_path=pdf_path,
            file_url=file_url,
            timeout=timeout,
        )

        debug_lines.append("upload success, polling extraction result")

        poll_response = poll_batch_result(
            batch_id=batch_id,
            base_url=base_url,
            token=token,
            timeout=timeout,
            interval=poll_interval,
        )

        saved_info = save_cloud_outputs(
            output_dir=output_dir,
            submit_response=submit_response,
            poll_response=poll_response,
            timeout=timeout,
        )

        debug_lines.append("task completed")
        if saved_info.get("full_zip_url"):
            debug_lines.append("downloaded result zip")
        if saved_info.get("extract_dir"):
            debug_lines.append(f"extract_dir={saved_info['extract_dir']}")

        stdout = "\n".join(debug_lines)
        return 0, stdout, ""

    except requests.HTTPError as exc:
        err_text = ""
        if exc.response is not None:
            try:
                err_text = exc.response.text
            except Exception:
                err_text = repr(exc.response)
        stderr = f"HTTPError: {exc}\n{err_text}"
        return 1, "\n".join(debug_lines), stderr

    except Exception as exc:
        stderr = f"{type(exc).__name__}: {exc}"
        return 1, "\n".join(debug_lines), stderr


def extract_one_pdf(
    pdf_path: Path,
    output_root: Path,
    overwrite: bool,
    retries: int,
    timeout: int | None,
    dry_run: bool,
    language: str,
    model_version: str,
    enable_table: bool,
    enable_formula: bool,
    is_ocr: bool,
    page_ranges: str | None,
    poll_interval: int,
) -> tuple[ExtractionLogEntry, ExtractionIndexEntry]:
    paper_id = sanitize_paper_id(pdf_path.stem)
    output_dir = output_root / paper_id

    print(f"  paper_id: {paper_id}", flush=True)
    print(f"  output_dir: {output_dir}", flush=True)

    if output_dir.exists() and has_useful_outputs(output_dir) and not overwrite:
        print("  already processed; skipping", flush=True)
        index = build_index_entry(paper_id, pdf_path, output_dir, "skipped")
        log = ExtractionLogEntry(
            paper_id=paper_id,
            pdf_path=str(pdf_path),
            output_dir=str(output_dir),
            backend="cloud-v4",
            status="skipped",
            attempt_count=0,
            useful_files_found=True,
            stdout_preview="",
            stderr_preview="",
            error_message="Already processed. Use --overwrite to reprocess.",
            timestamp=utc_now(),
        )
        return log, index

    if dry_run:
        print("  planned MinerU v4 flow:", flush=True)
        print("    1) POST /file-urls/batch", flush=True)
        print("    2) PUT file to presigned URL", flush=True)
        print("    3) GET /extract-results/batch/{batch_id}", flush=True)
        index = build_index_entry(paper_id, pdf_path, output_dir, "dry_run")
        log = ExtractionLogEntry(
            paper_id=paper_id,
            pdf_path=str(pdf_path),
            output_dir=str(output_dir),
            backend="cloud-v4",
            status="dry_run",
            attempt_count=0,
            useful_files_found=False,
            stdout_preview="",
            stderr_preview="",
            error_message="",
            timestamp=utc_now(),
        )
        return log, index

    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    attempts = max(1, retries + 1)
    last_stdout = ""
    last_stderr = ""
    last_error = ""
    attempts_used = 0

    for attempt in range(1, attempts + 1):
        attempts_used = attempt
        print(f"  attempt {attempt}/{attempts}", flush=True)

        code, stdout, stderr = run_cloud_backend_v4(
            pdf_path=pdf_path,
            output_dir=output_dir,
            paper_id=paper_id,
            timeout=timeout,
            language=language,
            model_version=model_version,
            enable_table=enable_table,
            enable_formula=enable_formula,
            is_ocr=is_ocr,
            page_ranges=page_ranges,
            poll_interval=poll_interval,
        )

        last_stdout = stdout
        last_stderr = stderr
        useful = has_useful_outputs(output_dir)

        print(f"  exit_code: {code}, useful_outputs: {useful}", flush=True)

        if code == 0 and useful:
            index = build_index_entry(paper_id, pdf_path, output_dir, "success")
            log = ExtractionLogEntry(
                paper_id=paper_id,
                pdf_path=str(pdf_path),
                output_dir=str(output_dir),
                backend="cloud-v4",
                status="success",
                attempt_count=attempts_used,
                useful_files_found=True,
                stdout_preview=preview(last_stdout),
                stderr_preview=preview(last_stderr),
                error_message="",
                timestamp=utc_now(),
            )
            return log, index

        last_error = f"exit_code={code}; useful_outputs={useful}"
        if stderr:
            last_error = stderr

        if attempt < attempts:
            print(f"  retrying after failure: {last_error}", flush=True)
            time.sleep(min(2 * attempt, 10))

    useful = has_useful_outputs(output_dir)
    status = "partial" if useful else "failed"
    index = build_index_entry(paper_id, pdf_path, output_dir, status)
    log = ExtractionLogEntry(
        paper_id=paper_id,
        pdf_path=str(pdf_path),
        output_dir=str(output_dir),
        backend="cloud-v4",
        status=status,
        attempt_count=attempts_used,
        useful_files_found=useful,
        stdout_preview=preview(last_stdout),
        stderr_preview=preview(last_stderr),
        error_message=last_error,
        timestamp=utc_now(),
    )
    return log, index


def run_batch(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    pdfs = discover_pdfs(input_dir, args.limit)
    print(f"Found {len(pdfs)} PDF(s) in {input_dir}", flush=True)
    print("Backend: cloud-v4", flush=True)
    print(f"Output dir: {output_root}", flush=True)
    if args.dry_run:
        print("Dry run enabled. No extraction will be executed.", flush=True)

    existing_log = load_existing_log(output_root)
    logs: list[ExtractionLogEntry] = []
    index_entries: list[ExtractionIndexEntry] = []

    for number, pdf_path in enumerate(pdfs, start=1):
        print(f"\n[{number}/{len(pdfs)}] {pdf_path.name}", flush=True)
        log, index = extract_one_pdf(
            pdf_path=pdf_path,
            output_root=output_root,
            overwrite=args.overwrite,
            retries=args.retries,
            timeout=args.timeout,
            dry_run=args.dry_run,
            language=args.language,
            model_version=args.model_version,
            enable_table=not args.disable_table,
            enable_formula=not args.disable_formula,
            is_ocr=args.enable_ocr,
            page_ranges=args.page_ranges,
            poll_interval=args.poll_interval,
        )
        logs.append(log)
        index_entries.append(index)
        print(f"  -> {log.status}", flush=True)
        if log.error_message and log.status in {"failed", "partial"}:
            print(f"  -> {log.error_message}", flush=True)

    if not args.dry_run:
        write_json(output_root / LOG_FILENAME, existing_log + [asdict(item) for item in logs])
        write_json(output_root / INDEX_FILENAME, [asdict(item) for item in index_entries])

    counts = {
        status: sum(1 for item in logs if item.status == status)
        for status in ["success", "partial", "failed", "skipped", "dry_run"]
    }

    print("\nBatch complete", flush=True)
    for status, count in counts.items():
        print(f"  {status}: {count}", flush=True)

    if args.dry_run:
        print("  log/index not written in dry-run mode", flush=True)
    else:
        print(f"  log: {output_root / LOG_FILENAME}", flush=True)
        print(f"  index: {output_root / INDEX_FILENAME}", flush=True)

    return 1 if counts["failed"] else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch extract local PDFs with official MinerU v4 API.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="PDF input directory.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="MinerU output root directory.")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess papers with existing outputs.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N PDFs.")
    parser.add_argument("--retries", type=int, default=1, help="Retry count after the first failed attempt.")
    parser.add_argument("--timeout", type=int, default=600, help="Per-paper timeout in seconds.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions only.")

    # MinerU v4 options
    parser.add_argument("--language", default="en", help="Language hint for MinerU.")
    parser.add_argument("--model-version", default="vlm", help="MinerU model version, e.g. vlm.")
    parser.add_argument("--page-ranges", default=None, help="Optional page range string.")
    parser.add_argument("--disable-table", action="store_true", help="Disable table extraction.")
    parser.add_argument("--disable-formula", action="store_true", help="Disable formula extraction.")
    parser.add_argument("--enable-ocr", action="store_true", help="Enable OCR.")
    parser.add_argument("--poll-interval", type=int, default=3, help="Polling interval in seconds.")

    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_batch(parse_args()))