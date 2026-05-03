"""Build and persist a FAISS vector index for MinerU chunks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from openai import OpenAI
from tqdm import tqdm

from .mineru_loader import load_mineru_papers
from .preprocess import chunk_papers
from .utils import DATA_DIR, VECTORSTORE_DIR, ensure_dirs, get_env


INDEX_FILE = "paper_chunks.faiss"
METADATA_FILE = "chunk_metadata.json"


def get_openai_client() -> OpenAI:
    """Create an OpenAI-compatible client."""
    api_key = get_env("OPENAI_API_KEY")
    base_url = get_env("OPENAI_BASE_URL")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required. Add it to .env or your environment.")
    return OpenAI(api_key=api_key, base_url=base_url)


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Embed text batches using an OpenAI-compatible embeddings endpoint."""
    client = get_openai_client()
    model = get_env("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    vectors: list[list[float]] = []

    for start in tqdm(range(0, len(texts), batch_size), desc="Embedding chunks"):
        batch = texts[start : start + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in response.data)

    arr = np.array(vectors, dtype="float32")
    faiss.normalize_L2(arr)
    return arr


def build_index(
    data_dir: str | Path = DATA_DIR,
    vectorstore_dir: str | Path = VECTORSTORE_DIR,
    chunk_size: int = 900,
    overlap: int = 150,
) -> tuple[Path, Path]:
    """Load MinerU files, chunk them, embed chunks, and save FAISS artifacts."""
    vectorstore = Path(vectorstore_dir)
    ensure_dirs([vectorstore])

    papers = load_mineru_papers(data_dir)
    chunks = chunk_papers(papers, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise RuntimeError(f"No usable chunks found in {data_dir}")

    embeddings = embed_texts([chunk["text"] for chunk in chunks])
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    index_path = vectorstore / INDEX_FILE
    metadata_path = vectorstore / METADATA_FILE
    faiss.write_index(index, str(index_path))
    metadata_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    return index_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a FAISS index from MinerU files.")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--vectorstore-dir", default=str(VECTORSTORE_DIR))
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    args = parser.parse_args()

    index_path, metadata_path = build_index(
        data_dir=args.data_dir,
        vectorstore_dir=args.vectorstore_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    print(f"Saved FAISS index: {index_path}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
