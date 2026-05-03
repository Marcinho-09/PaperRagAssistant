# Paper RAG Assistant

A lightweight research-paper RAG assistant for evidence-grounded question answering and cross-paper comparison over MinerU-extracted paper content.

The current project is organized around papers on memory evolution in LLMs, agents, and AI systems. The core RAG app works over cleaned MinerU Markdown files, while optional scripts support PDF extraction and memory-specific structured information extraction.

This repository may include a small prepared sample corpus under `data/mineru/`. Raw PDFs and full MinerU extraction outputs are not included. To reproduce or extend the corpus, collect papers yourself, place them under `data/paper/`, run MinerU extraction, and then prepare the clean RAG corpus.

## What This Project Does

- Converts local paper PDFs into MinerU extraction outputs
- Prepares clean Markdown files for RAG indexing
- Builds a local FAISS vector index
- Answers questions with supporting evidence passages
- Supports cross-paper comparison mode
- Flags weak or insufficient evidence
- Provides a minimal Streamlit frontend
- Optionally extracts structured memory-evolution metadata from papers

## Current Data Flow

```text
data/paper/*.pdf
        |
        | scripts/batch_extract_mineru.py
        v
data/mineru_output/<paper_id>/extracted/full.md
        |
        | scripts/prepare_rag_corpus.py
        v
data/mineru/<paper_id>.md
        |
        | python -m src.index_builder
        v
vectorstore/paper_chunks.faiss
vectorstore/chunk_metadata.json
        |
        | streamlit run app.py
        v
Paper RAG Assistant UI
```

## Project Structure

```text
paper-rag-assistant/
  README.md
  requirements.txt
  .env.example
  app.py
  scripts/
    batch_extract_mineru.py
    prepare_rag_corpus.py
  src/
    mineru_loader.py
    preprocess.py
    index_builder.py
    retriever.py
    qa.py
    compare.py
    evidence.py
    utils.py
  data/
    paper/                 # local PDFs, ignored by git
    mineru_output/          # full MinerU outputs, ignored by git
    mineru/                 # cleaned RAG-ready Markdown, sample files may be committed
    memory_level_prompt.md
    memory_level_schema.json
  vectorstore/
  outputs/
  examples/
```

`data/mineru_output/` stores raw MinerU outputs and is ignored by git. `data/paper/` stores local PDFs and is also ignored by git. `data/mineru/` stores clean RAG-ready Markdown files; this folder can include a small prepared sample corpus for demo purposes. `vectorstore/` stores generated FAISS artifacts and is ignored by git.

## Data Policy

This repo does not ship raw research PDFs. Users should collect papers themselves according to the papers' licenses and terms.

The recommended GitHub setup is:

- commit source code, README, examples, prompts, schemas, and `.env.example`
- commit selected cleaned Markdown samples in `data/mineru/`
- do not commit `.env`
- do not commit raw PDFs in `data/paper/`
- do not commit full MinerU outputs in `data/mineru_output/`
- do not commit generated FAISS files in `vectorstore/`

## Setup

Create a Conda environment:

```bash
conda create -n paper-rag python=3.11 -y
conda activate paper-rag
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create `.env`:

```bash
copy .env.example .env
```

Fill in:

```text
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBED_MODEL=text-embedding-3-small
```

Any OpenAI-compatible provider can be used if it supports chat completions and embeddings.

## Step 1: Extract PDFs With MinerU

Put PDFs here:

```text
data/paper/
```

PDF files are local inputs only and are ignored by git. If you clone this project from GitHub, you need to add your own PDFs before running this step.

Dry run one paper:

```bash
python scripts/batch_extract_mineru.py --backend local --limit 1 --dry-run
```

Run local MinerU:

```bash
python scripts/batch_extract_mineru.py --backend local --cmd-template "mineru -p {input} -o {output}"
```

Run cloud MinerU:

```bash
set MINERU_API_URL=https://your-mineru-api.example/extract
set MINERU_API_KEY=your_api_key
python scripts/batch_extract_mineru.py --backend cloud
```

Useful options:

```bash
python scripts/batch_extract_mineru.py --backend local --limit 3
python scripts/batch_extract_mineru.py --backend local --overwrite
python scripts/batch_extract_mineru.py --backend cloud --retries 2 --timeout 1200
```

The script writes:

```text
data/mineru_output/extraction_log.json
data/mineru_output/extraction_index.json
```

## Step 2: Prepare Clean RAG Corpus

MinerU output folders contain many intermediate files. The RAG app should usually index only each paper's main `full.md`.

If the repository already includes sample files in `data/mineru/`, you can skip this step and build the FAISS index directly. Run this step when you have new outputs in `data/mineru_output/`.

Copy all `full.md` files into `data/mineru/<paper_id>.md`:

```bash
python scripts/prepare_rag_corpus.py
```

Preview first:

```bash
python scripts/prepare_rag_corpus.py --limit 3 --dry-run
```

Overwrite existing prepared Markdown files:

```bash
python scripts/prepare_rag_corpus.py --overwrite
```

This creates:

```text
data/mineru/<paper_id>.md
data/mineru/rag_corpus_manifest.json
```

## Step 3: Build FAISS Index

Build the vector index from `data/mineru/`:

```bash
python -m src.index_builder
```

This creates:

```text
vectorstore/paper_chunks.faiss
vectorstore/chunk_metadata.json
```

## Step 4: Run Streamlit App

```bash
streamlit run app.py
```

The app supports:

- QA mode
- Compare mode
- Auto mode
- top-k evidence control
- evidence passage display
- source paper display
- evidence sufficiency warning
- agreement/conflict analysis in compare mode

## Example Questions

```text
How do these papers define long-term memory for LLM agents?
```

```text
Compare the memory update mechanisms used across the papers.
```

```text
Which papers discuss forgetting, pruning, or memory compression?
```

```text
Do the papers agree that reflection improves agent memory?
```

More examples are in `examples/example_questions.md`.

## Optional: Memory-Level Structured Extraction Design

This is not required for the RAG app.

The repository currently includes a memory-evolution extraction prompt and JSON schema:

```text
data/memory_level_prompt.md
data/memory_level_schema.json
```

These files are useful if you later want structured research tables or a memory-evolution taxonomy with fields such as:

- memory type
- storage location
- memory representation
- update trigger
- forgetting/pruning strategy
- usage in planning/tool use/reflection
- evaluation tasks and reported effects

There is no required `outputs/memory_extractions/` directory for the RAG workflow. It can be deleted safely when you are only running the QA/compare app.

## How The RAG Works

1. `src/mineru_loader.py` loads Markdown/JSON files from `data/mineru/`.
2. `src/preprocess.py` cleans text and creates metadata-rich chunks.
3. `src/index_builder.py` embeds chunks and saves a FAISS index.
4. `src/retriever.py` retrieves relevant chunks.
5. `src/qa.py` builds grounded QA prompts.
6. `src/compare.py` builds cross-paper comparison prompts.
7. `src/evidence.py` provides lightweight sufficiency and agreement/conflict heuristics.
8. `app.py` exposes the workflow in Streamlit.

## Evidence Grounding

The app is intentionally conservative. It shows retrieved passages, source files, paper titles, section titles, and retrieval scores. If retrieved evidence is sparse or weak, the answer is flagged as potentially insufficient.

## Recommended Workflow

For normal use:

```bash
python scripts/prepare_rag_corpus.py --overwrite
python -m src.index_builder
streamlit run app.py
```

For a fresh PDF collection:

```bash
python scripts/batch_extract_mineru.py --backend local --cmd-template "mineru -p {input} -o {output}"
python scripts/prepare_rag_corpus.py --overwrite
python -m src.index_builder
streamlit run app.py
```

## Future Improvements

- Add reranking for better evidence precision
- Add paper filters in the Streamlit UI
- Add exportable citations and evidence reports
- Add local embedding model support
- Add tests with small synthetic MinerU outputs
- Use structured memory extraction outputs as metadata filters for RAG
