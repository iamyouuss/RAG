*This project has been created as part of the 42 curriculum by <login>.*

# RAG against the machine

## Description

**RAG against the machine** is a Retrieval-Augmented Generation (RAG) pipeline built in Python to answer technical questions about the **vLLM** codebase (`vllm-0.10.1`). Instead of relying on a language model's frozen pre-training knowledge, the system ingests the repository into a fast local lexical index, retrieves the most relevant code and documentation snippets for a given query, and feeds them to `Qwen/Qwen3-0.6B` to generate grounded, structured JSON answers.

The project is structured around four stages:
1. **Indexing:** Split Python source code and Markdown/text documentation using distinct chunking strategies and build a persistent lexical index.
2. **Retrieving:** Rank and return the top-$k$ source locations (`file_path`, `first_character_index`, `last_character_index`) within the strict 2000-character context limit.
3. **Augmenting & Generating:** Inject the retrieved snippets into `Qwen/Qwen3-0.6B` to produce grounded natural-language answers validated with Pydantic.
4. **Evaluating:** Measure retrieval quality with `Recall@k` (using an IoU threshold of `0.05` on exact file paths).

---

## Instructions

### Prerequisites & Installation

This project uses **`uv`** for dependency and environment management. From the repository root:

```bash
uv sync
```

You can also use the provided `Makefile` rules:

| Command | Description |
| :--- | :--- |
| `make install` | Install project dependencies via `uv sync` |
| `make run` | Run the main CLI entry point |
| `make debug` | Run the main script with Python's `pdb` debugger |
| `make clean` | Remove temporary caches (`__pycache__`, `.mypy_cache`, etc.) |
| `make lint` | Run `flake8` and `mypy` with mandatory flags |
| `make lint-strict` | Run `flake8` and `mypy --strict` |
| `make eval` | Run the full retrieval evaluation flow (`index` → `search_dataset` → `evaluate` → `moulinette`) |
| `make eval-answers` | Generate answers for the public datasets (`answer_dataset`) |

### Full Evaluation Pipeline Commands

Below are all the pipeline stages in order, ready to run during peer-evaluation. All paths are configurable via CLI arguments and never hard-coded.

#### 1. Index the corpus
Ingests `data/raw/` and saves the index and chunk metadata under `data/processed/`:

```bash
uv run python -m src index --max_chunk_size 2000
```

#### 2. Search over datasets (Batch Retrieval)
Always scope `--save_directory` by dataset folder (`UnansweredQuestions` or `AnsweredQuestions`) to avoid overwriting files with identical names.

* **Docs dataset:**
```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

* **Code dataset:**
```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

#### 3. Official Evaluation with `moulinette`
Run the provided `moulinette` binary (pass the student results first, the ground-truth `AnsweredQuestions` dataset second):

* **Docs dataset (threshold: $\ge$ 80% Recall@5):**
```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 \
  --max_context_length 2000
```

* **Code dataset (threshold: $\ge$ 50% Recall@5):**
```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 \
  --max_context_length 2000
```

#### 4. Internal Evaluation (Self-Testing)
Compute local `Recall@k` without calling `moulinette`:

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

#### 5. Answer Generation over datasets (Batch Generation)
Reads the JSON produced by `search_dataset` and generates answers with `Qwen/Qwen3-0.6B`:

* **Docs dataset:**
```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

* **Code dataset:**
```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

---

## Example Usage

### Single-Query Search
Retrieve the top-5 most relevant snippets for a single question:

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
```

### Single-Query Answer
Retrieve context and generate a grounded answer for a single question:

```bash
uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" --k 5
```

---

## System Architecture

The codebase lives in `src/` and is organized into modular components with strict Pydantic validation at stage boundaries:

```text
data/raw/ (vLLM corpus)
   │
   ▼
src/Chunker.py ──► Splits .py (AST) and .md/.txt (Markdown) into <= 2000-char chunks
   │
   ▼
src/Indexer.py ──► Tokenizes chunks and builds the inverted lexical index
   │
   ▼
data/processed/ (index.json & sources.json)
   │
   ▼
src/Retriever.py ──► Scores queries against the index and returns top-k MinimalSource spans
   │
   ▼
src/Generator.py ──► Builds context prompt and generates answers with Qwen/Qwen3-0.6B
   │
   ▼
data/output/ (StudentSearchResults & StudentSearchResultsAndAnswer JSON)
```

* **`src/models.py`**: Pydantic v2 data models (`MinimalSource`, `UnansweredQuestion`, `AnsweredQuestion`, `RagDataset`, `MinimalSearchResults`, `MinimalAnswer`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`) and centralized `Paths` configuration.
* **`src/Cli.py` & `src/__main__.py`**: Python Fire CLI exposing `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, and `evaluate`, with `tqdm` progress bars and graceful error handling for edge cases (empty queries, `k=0`, missing files, malformed JSON).

---

## Chunking Strategy

Because Python code and Markdown documentation have different structures, `Chunker` implements two distinct strategies powered by `chonkie` (measuring sizes in characters via `tokenizer="character"`):

1. **Python Code Chunking (`.py`):** Uses `CodeChunker(language="python")` backed by Tree-sitter AST parsing. It preserves syntactic boundaries (classes, functions, decorators, comments) rather than cutting mid-statement.
2. **Markdown / Text Chunking (`.md`, `.txt`):** Uses `RecursiveChunker.from_recipe("markdown")`, which splits hierarchically on Markdown headers (`#`, `##`, `###`), paragraphs, and sentences.
3. **Context Overlap & Hard Cap:** An `OverlapRefinery` (`method="suffix"`, `merge=True`) adds a bounded overlap (`min(200, max_chunk_size // 4)`) between adjacent chunks, while base chunk sizes are reduced accordingly (`max(1, max_chunk_size - overlap)`). A final safety fallback re-slices any oversized block directly from the original file content so that `last_character_index - first_character_index <= max_chunk_size` is strictly guaranteed for every chunk.

---

## Retrieval Method

Retrieval relies on a classic lexical scoring engine (**BM25**) persisted in `data/processed/`:
* Each chunk is tokenized and indexed with term frequencies and document statistics, keeping exact character offsets (`first_character_index`, `last_character_index`) and exact relative `file_path` strings (`data/raw/vllm-0.10.1/...`).
* At query time, `Retriever` scores candidate chunks against the query tokens and returns the top-$k$ `MinimalSource` objects in milliseconds, supporting both single-query and batch dataset retrieval.

---

## Performance Analysis

| Metric | Target Requirement | Measured Result |
| :--- | :--- | :--- |
| **Indexing Time** | $\le$ 5 minutes | `> 2:00` |
| **Retrieval Throughput** | $\le$ 90s for 200 questions | `> 00:20` |
| **Docs Recall@5** | $\ge$ 80.0% | `89.0%` |
| **Code Recall@5** | $\ge$ 50.0% | `56.6%` |

* **Impact of Chunk Size & Overlap:** Keeping chunks under 2000 characters with a ~200-character suffix overlap prevents relevant answers from being split across boundaries while staying strictly compliant with `moulinette`'s `max_context_length`.
* **Generation Quality (`Qwen/Qwen3-0.6B`):** Grounding answers in the top retrieved snippets yields concise, accurate responses for flags, endpoints, versions, and API usage. Disabling thinking mode (`enable_thinking=False`) and using deterministic decoding prevents truncated `<think>` blocks and reduces false `"I don't know."` responses.

---

## Design Decisions

* **`chonkie` for Dual-Strategy Chunking:** Lightweight, fast on CPU, and natively exposes character-level `start_index` and `end_index` for both Tree-sitter AST code chunking and Markdown recursive chunking.
* **Pydantic v2 Models:** Enforces strict schema validation between pipeline stages and ensures JSON outputs match the exact structure expected by `moulinette`.
* **`pathlib.Path` & Centralized `Paths`:** Replaces ad-hoc string concatenation with clean path composition while keeping all CLI path arguments configurable (`str | Path`).
* **Strict Static Typing & Linting:** Full type annotations verified with `mypy --strict` and `flake8`, with third-party untyped library overrides declared in `pyproject.toml`.

---

## Challenges Faced

* **Enforcing the 2000-Character Limit with Overlap:** Merging suffix overlap with `OverlapRefinery` initially risked pushing chunks above 2000 characters or desynchronizing `end_index` from `len(chunk.text)`. This was solved by reserving the overlap budget upfront (`max_chunk_size - overlap`), recalculating `end_idx` against the original file content, and adding a hard-cap fallback slicer.
* **`Qwen3-0.6B` Reasoning Leaks:** By default, Qwen3 emits `<think>...</think>` reasoning traces that can hit `max_new_tokens` before producing a final answer. Disabling thinking mode in the chat template resolved truncated outputs and improved CPU latency.
* **Strict `mypy` Compliance:** Resolving `str | Path` CLI signatures and `chonkie`'s overloaded `__call__` return types required using `.chunk()` explicitly and installing `mypy` and `types-tqdm` inside the `uv` virtual environment.

---

## Resources

### References
* **vLLM Documentation:** [https://docs.vllm.ai/](https://docs.vllm.ai/)
* **Chonkie Documentation:** [https://docs.chonkie.ai/](https://docs.chonkie.ai/)
* **Pydantic v2 Documentation:** [https://docs.pydantic.dev/](https://docs.pydantic.dev/)
* **Python Fire:** [https://github.com/google/python-fire](https://github.com/google/python-fire)
* **Qwen3-0.6B Model Card:** [https://huggingface.co/Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
* **Okapi BM25 & Information Retrieval:** Robertson, S., & Zaragoza, H. (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*.

### AI Usage Disclosure
AI assistance was used during this project for:
* Exploring and comparing Python chunking libraries (`chonkie`, `tree-sitter`, `langchain-text-splitters`).
* Debugging edge cases in `Chunker.py` (character index alignment, overlap bounds) and `Cli.py` (`pathlib` refactoring, `mypy --strict` type errors).
* Structuring the `Makefile` evaluation rules and drafting/reviewing the `README.md` documentation.

All architectural decisions, code integration, testing, and validation against `moulinette` were reviewed, understood, and verified manually.