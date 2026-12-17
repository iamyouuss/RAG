*This project has been created as part of the 42 curriculum by yghergho.*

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
| `make run` | Run the full pipeline: `index` → `search_dataset` → `moulinette` (if present at `./moulinette`) → `answer_dataset`, on both public datasets |
| `make debug` | Run the CLI under Python's `pdb` debugger (`python -m pdb -m src`) |
| `make clean` | Remove temporary caches (`__pycache__`, `.mypy_cache`) |
| `make fclean` | `clean` + remove generated data (`data/processed`, `data/output`) and the virtual environment (`.venv`) |
| `make lint` | Run `flake8 .` and `mypy .` with the mandatory flags |
| `make lint-strict` | Run `flake8 .` and `mypy . --strict` |

`flake8` and `mypy` only check the project sources: the vLLM corpus (`data/`) and the virtual environment (`.venv/`) are excluded in `.flake8` and `pyproject.toml`.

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
Compute `Recall@1/3/5/10` locally, with the same definition as `moulinette` (share of the expected sources of each question found in the top-k results, same file and IoU ≥ 0.05, averaged over questions). It never calls `moulinette`:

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
* **`src/Cli.py` & `src/__main__.py`**: Python Fire CLI exposing `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, and `evaluate`, with `tqdm` progress bars and graceful error handling for edge cases (empty or nonsensical queries, `k=0` or non-integer `k`, `max_chunk_size` outside `1..2000`, missing files, directories given as files, malformed JSON, JSON not matching the models, unwritable output directories, `Ctrl+C`). Every input and output path is a CLI argument.
* **`src/Generator.py`**: loads `Qwen/Qwen3-0.6B` with `transformers`, builds the prompt from the retrieved spans (read back from the corpus files) and generates the answers.

---

## Chunking Strategy

Because Python code and Markdown documentation have different structures, `Chunker` implements two distinct strategies powered by `chonkie` (measuring sizes in characters via `tokenizer="character"`):

1. **Python Code Chunking (`.py`):** Uses `CodeChunker(language="python")` backed by Tree-sitter AST parsing. It preserves syntactic boundaries (classes, functions, decorators, comments) rather than cutting mid-statement.
2. **Markdown / Text Chunking (`.md`, `.txt`):** Uses `RecursiveChunker.from_recipe("markdown")`, which splits hierarchically on Markdown headers (`#`, `##`, `###`), paragraphs, and sentences.
3. **Context Overlap & Hard Cap:** An `OverlapRefinery` (`method="suffix"`, `merge=True`) adds a bounded overlap (`min(200, max_chunk_size // 4)`) between adjacent chunks, while base chunk sizes are reduced accordingly (`max(1, max_chunk_size - overlap)`). A final safety fallback re-slices any oversized block directly from the original file content so that `last_character_index - first_character_index <= max_chunk_size` is strictly guaranteed for every chunk.

---

## Retrieval Method

Retrieval relies on a classic lexical ranking function, **BM25 (Okapi)**, computed on an inverted index persisted in `data/processed/`:

* **Indexing (`Indexer`)**: each chunk is lower-cased and split on `\w+` (so `load_lora_adapter`, `VLLM_RPC_TIMEOUT` or `--max-model-len` parts stay matchable as identifiers), English stop words are removed, and the term frequency of every remaining word is stored per chunk: `index[word][chunk_id] = tf`. An identifier containing `_` is indexed both whole and split into its parts (`load_lora_adapter` → `load_lora_adapter`, `load`, `lora`, `adapter`), and a question goes through the same function, so its identifiers are split the same way: a question written in plain words ("load a LoRA adapter") or quoting the identifier both match the code that defines it. This raised code Recall@5 from 56.6% to 71.7%. `sources.json` maps each `chunk_id` to its `MinimalSource` (exact `file_path` and character offsets).
* **Scoring (`Retriever`)**: the query goes through the same cleaning (`Indexer.clean_content`), then every chunk containing at least one query word is scored with

  `score(chunk) = Σ_word IDF(word) · tf·(k1 + 1) / (tf + k1·(1 − b + b·len(chunk)/avg_len))`

  with `IDF(word) = ln(1 + (N − df + 0.5) / (df + 0.5))`, `k1 = 1.5`, `b = 0.75`, `N` the number of chunks, `df` the number of chunks containing the word, and lengths measured in characters.
* **Ranking**: chunks are sorted by score and the top-`k` `MinimalSource` objects are returned. Only chunks sharing a word with the query are scored, which keeps a query in the millisecond range.

---

## Answer Generation

`Generator` turns the retrieved spans into an answer with `Qwen/Qwen3-0.6B`, on CPU, through a `transformers` text-generation `pipeline`:

* **Context**: the top 3 sources are read back from the corpus files and put in the prompt with a label and their path (`[Source 1] data/raw/vllm-0.10.1/docs/features/lora.md`), so the model knows where each snippet comes from. The context is capped at **4500 characters** (about 1200 tokens): beyond that, the small model gets lost and generation slows down.
* **Prompt strategy**: the system prompt asks for 1 or 2 short plain-text sentences using only the sources, quoting identifiers exactly. The instruction is repeated after the question, because a 0.6B model tends to forget a system prompt placed before ~1000 tokens of context.
* **No guessing**: if no source contains the answer, the model must reply a fixed sentence. Such a refusal is retried once with sources 4 to 6; if it still refuses, the answer becomes *"The retrieved sources do not contain this information."* rather than an invented one. Empty questions or questions without sources get a fixed answer without calling the model.
* **Decoding**: thinking mode disabled (`enable_thinking=False`), greedy decoding (`do_sample=False`), `repetition_penalty=1.1`, at most 150 new tokens.

---

## Performance Analysis

Retrieval measured on the public datasets with the provided `moulinette` (`--k 10 --max_context_length 2000`), on an Intel Core i5-7500 (4 cores, CPU only):

| Metric | Target Requirement | Measured Result |
| :--- | :--- | :--- |
| **Indexing Time** | $\le$ 5 minutes | **26 to 45 s** over several runs (1969 files found, 1847 non-empty files indexed, 14698 chunks) |
| **Retrieval Throughput** | $\le$ 90s for 200 questions | **18 to 28 s** for 199 questions over several runs (both datasets, index loading included) |
| **Docs Recall@5** | $\ge$ 80.0% | **90.0%** (R@1 62.0%, R@3 84.0%, R@10 92.0%) |
| **Code Recall@5** | $\ge$ 50.0% | **71.7%** (R@1 48.5%, R@3 65.7%, R@10 75.8%) |

### Effect of the chunk size on recall@k

| `--max_chunk_size` | Chunks | Docs R@1 | Docs R@5 | Code R@1 | Code R@5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 500 | 69651 | 66.0% | 83.0% | 38.4% | 60.6% |
| 1000 | 32462 | 61.0% | 86.0% | 42.4% | 68.7% |
| 1500 | 20128 | 58.0% | 86.0% | 47.5% | 68.7% |
| 2000 (default) | 14698 | 62.0% | **90.0%** | 48.5% | **71.7%** |

Small chunks hurt recall: a 500-character chunk overlaps a smaller part of the reference span (lower IoU), and BM25 gets fewer words to match a paraphrased question. 2000 characters, the largest size allowed, gives the best Recall@5 on both datasets.

### Effect of the BM25 parameters on Recall@5

| Setting | Docs | Code |
| :--- | :--- | :--- |
| `k1 = 1.5`, `b = 0.75` (default) | **90.0%** | 71.7% |
| `k1 = 0` (term frequency ignored) | 80.0% | 70.7% |
| `k1 = 2` | 89.0% | 72.7% |
| `b = 0` (no length normalisation) | 86.0% | 72.7% |
| `b = 1` (full length normalisation) | 88.0% | 68.7% |
| Plain TF-IDF (`tf × ln(N/df)`) instead of BM25 | 44.0% | 37.4% |

The standard values give the best docs recall; `k1 = 2` or `b = 0` gain one point on the code dataset but lose one to four points on the docs dataset.

### Answer generation

Measured on an Intel Core Ultra 7 265 (CPU only):

| | Before optimisation | After |
| :--- | :--- | :--- |
| Time per question | ~17 s | **~6.5 s** (a full 100-question dataset in ~11 min) |
| Answers containing a truncated `<think>` block (30-question sample) | 3 | 0 |
| "I don't know" answers (same 30-question sample) | 4 | 0 |
| Refusals although the context held the answer (35-question sample, final version) | - | 0 |

When the right source is in the context, the answers are mostly correct or partially incomplete (missing items in a list). Most remaining wrong answers come from code questions whose right source was not retrieved: the 0.6B model then tends to copy a plausible value from a neighbouring chunk. Improving code retrieval is the main lever left.

---

## Design Decisions

* **`chonkie` for Dual-Strategy Chunking:** Lightweight, fast on CPU, and natively exposes character-level `start_index` and `end_index` for both Tree-sitter AST code chunking and Markdown recursive chunking.
* **BM25 over TF-IDF:** term-frequency saturation (`k1`) and length normalisation (`b`) avoid favouring long chunks that repeat a common word, which matters on code where identifiers are repeated many times. On this index, plain TF-IDF reaches only 44.0% (docs) and 37.4% (code) Recall@5, against 90.0% and 71.7% with BM25.
* **Identifiers kept whole and split:** tokens are split on `\w+` without stemming, so a question quoting `enable_prompt_embeds` matches the chunk that defines it; the parts of an identifier (`enable`, `prompt`, `embeds`) are added as well, on both the chunk and the question side, so a question written in plain words matches it too.
* **Pydantic v2 Models:** Enforces strict schema validation between pipeline stages and ensures JSON outputs match the exact structure expected by `moulinette`.
* **Generation one question at a time:** batching was measured slower on CPU (8.7 s/question with batch 1, 13.1 s with batch 4, 19.3 s with batch 8): padding adds work and every sequence of a batch waits for the longest answer.
* **Half of the logical cores for PyTorch:** on a hybrid CPU (performance + efficiency cores), using every core was slower (8.7 s vs 6.4 s per question with 8 threads): fast cores wait for slow ones at every matrix product.
* **Refusing rather than guessing:** grading values answers grounded in the sources; a fixed "not found" answer is better than a confident invented value.
* **`pathlib.Path` & Centralized `Paths`:** Replaces ad-hoc string concatenation with clean path composition while keeping all CLI path arguments configurable (`str | Path`).
* **Strict Static Typing & Linting:** Full type annotations verified with `mypy --strict` and `flake8`, with third-party untyped library overrides declared in `pyproject.toml`.

---

## Challenges Faced

* **Enforcing the 2000-Character Limit with Overlap:** Merging suffix overlap with `OverlapRefinery` initially risked pushing chunks above 2000 characters or desynchronizing `end_index` from `len(chunk.text)`. This was solved by reserving the overlap budget upfront (`max_chunk_size - overlap`), recalculating `end_idx` against the original file content, and adding a hard-cap fallback slicer.
* **`Qwen3-0.6B` Reasoning Leaks:** By default, Qwen3 emits `<think>...</think>` reasoning traces that can hit `max_new_tokens` before producing a final answer, so a truncated reasoning was saved as the answer. Disabling thinking mode in the chat template resolved truncated outputs and cut generation time (17 s to 11 s per question, before the other optimisations).
* **"I don't know" vs hallucinations:** allowing the model to say "I don't know" made it refuse even when the context held the answer; forbidding it made it invent answers when the context did not. The compromise is a strict refusal instruction, a retry with the next sources, then a fixed "not found" answer.
* **Lint scope:** `flake8 .` and `mypy .` also scanned `.venv/` and the vLLM corpus in `data/raw/`; both are now excluded in the configuration so that the commands of the subject run as written.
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
* Optimising answer generation in `Generator.py` (disabling thinking mode, greedy decoding, prompt structure, context limit, thread count, refusal fallback), measuring each change on sample questions, and analysing the generated answers against the reference answers.
* Hardening the CLI against degenerate inputs (input validation, JSON loading, recall computation aligned with `moulinette`).

All architectural decisions, code integration, testing, and validation against `moulinette` were reviewed, understood, and verified manually.