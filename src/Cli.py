import uuid
from typing import TypeVar
from .Indexer import Indexer
from .Chunker import Chunker
from .Retriever import Retriever
from .Generator import NO_SOURCE_ANSWER, Generator
from .models import (AnsweredQuestion, MinimalAnswer, MinimalSearchResults,
                     MinimalSource, Paths, RagDataset, StudentSearchResults,
                     StudentSearchResultsAndAnswer)
from pathlib import Path
from pydantic import BaseModel, ValidationError
import os
import sys
import json
from tqdm import tqdm

MAX_ALLOWED_CHUNK_SIZE = 2000
RECALL_KS = (1, 3, 5, 10)
ModelT = TypeVar("ModelT", bound=BaseModel)


class CLI():
    """Provide operations for indexing, retrieval, generation, and evaluation.
    """

    def __init__(self) -> None:
        """Initialize a CLI instance."""
        self.files_path: list[str]

    def _valid_k(self, k: object) -> bool:
        """Check that k is a strictly positive integer and explain if not.

        Args:
            k: Value received from the command line.

        Returns:
            True if k can be used as a number of results.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            print(f"Invalid value for k: {k!r}. It should be an integer "
                  "superior to 0.")
            return False
        return True

    def _load_json(self, path: str | Path, model: type[ModelT]
                   ) -> ModelT | None:
        """Read a JSON file and validate it against a pydantic model.

        Args:
            path: Path of the JSON file.
            model: Pydantic model the content must follow.

        Returns:
            The validated model, or None if the file cannot be used.
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                return model.model_validate(json.load(f))
        except FileNotFoundError:
            print(f"Error: file '{path}' not found")
        except json.JSONDecodeError:
            print(f"Error: '{path}' is not valid JSON")
        except ValidationError:
            print(f"Error: '{path}' does not match the "
                  f"{model.__name__} format")
        except (OSError, UnicodeDecodeError) as e:
            print(f"Error: cannot read '{path}': {e}")
        return None

    def _save_json(self, data: BaseModel, save_directory: str | Path,
                   file_name: str) -> Path | None:
        """Write a pydantic model as JSON in a directory.

        Args:
            data: Model to save.
            save_directory: Directory where the file is written.
            file_name: Name of the written file.

        Returns:
            The path of the saved file, or None if it could not be written.
        """
        try:
            save_dir = Path(save_directory)
            save_dir.mkdir(parents=True, exist_ok=True)
            path_to_save = save_dir / file_name
            with open(path_to_save, "w", encoding="utf-8") as f:
                json.dump(data.model_dump(), f, indent=4)
            return path_to_save
        except OSError as e:
            print(f"Error: cannot save results in '{save_directory}': {e}")
            return None

    def _init_retriever(self, processed_dir: str | Path) -> Retriever | None:
        """Initialize a retriever from processed data.

        Args:
            processed_dir: Directory containing processed index and sources.

        Returns:
            An initialized retriever, or None when processed data is missing.
        """
        try:
            return Retriever(processed_dir)
        except FileNotFoundError:
            print("Cannot access processed data for retrieving. "
                  "Did you run the 'index' command?")
        except (json.JSONDecodeError, ValidationError, KeyError,
                OSError):
            print(f"Processed data in '{processed_dir}' is corrupted. "
                  "Run the 'index' command again.")
        return None

    def _process_data(self, path_to_raw: str | Path) -> None:
        """Discover supported source files under a raw-data directory.

        Args:
            path_to_raw: Directory containing raw source files.
        """
        self.files_path = []
        for root, _, files in os.walk(path_to_raw):
            for file in files:
                if file.endswith((".txt", ".md", ".py")):
                    file_path = os.path.join(root, file)
                    self.files_path.append(file_path)

    def index(self, max_chunk_size: int = 2000,
              raw_dir: str | Path = Paths.RAW,
              processed_dir: str | Path = Paths.PROCESSED) -> None:
        """Chunk raw files and save the generated index and source metadata.

        Args:
            max_chunk_size: Maximum character count for a generated chunk.
            raw_dir: Directory containing raw source files.
            processed_dir: Directory where index and source JSON files are
            saved.
        """
        if (isinstance(max_chunk_size, bool)
                or not isinstance(max_chunk_size, int)
                or not 0 < max_chunk_size <= MAX_ALLOWED_CHUNK_SIZE):
            print(f"Invalid value for max_chunk_size: {max_chunk_size!r}. "
                  "It should be an integer between 1 and "
                  f"{MAX_ALLOWED_CHUNK_SIZE}.")
            sys.exit(1)
        if not os.path.isdir(raw_dir):
            print(f"Error: raw data directory '{raw_dir}' not found")
            sys.exit(1)
        self._process_data(raw_dir)

        indexer = Indexer()
        chunker = Chunker(max_chunk_size, indexer)

        for file_path in tqdm(self.files_path,
                              desc="Indexing raw data", unit="file"):
            chunker.chunk_file(file_path)

        try:
            os.makedirs(processed_dir, exist_ok=True)
            processed_dir = Path(processed_dir)
            path_to_sources = processed_dir / "sources.json"
            path_to_index = processed_dir / "index.json"

            with open(path_to_sources, "w", encoding="utf-8") as f:
                json.dump(chunker.sources, f,
                          default=lambda x: x.model_dump(), indent=4)

            with open(path_to_index, "w", encoding="utf-8") as f:
                json.dump(indexer.index, f, indent=4)
        except OSError as e:
            print(f"Error occurred while saving index and sources: {e}")
            sys.exit(1)
        print(f"Ingestion complete! Indexed {len(chunker.sources)} chunks "
              f"under '{processed_dir}'")

    def search(self, query: str, k: int = 10,
               processed_dir: str | Path = Paths.PROCESSED) -> None:
        """Search one query and print the matching source locations.

        Args:
            query: Search query text.
            k: Maximum number of sources to retrieve.
            processed_dir: Directory containing processed retrieval data.
        """
        if not self._valid_k(k):
            sys.exit(1)
        retriever = self._init_retriever(processed_dir)
        if retriever is None:
            sys.exit(1)
        sources = retriever.single_retrieve(str(query), k)
        if not sources:
            print("No source found for this query.")
        for source in sources:
            print(f"{source.file_path} [{source.first_character_index}:"
                  f"{source.last_character_index}]")

    def search_dataset(self, dataset_path: str | Path, k: int = 10,
                       save_directory: str | Path = Paths.SEARCH_RESULTS,
                       processed_dir: str | Path = Paths.PROCESSED) -> None:
        """Retrieve sources for a question dataset and save the results.

        Args:
            dataset_path: Path to the JSON question dataset.
            k: Maximum number of sources to retrieve per question.
            save_directory: Directory where search results are saved.
            processed_dir: Directory containing processed retrieval data.
        """
        if not self._valid_k(k):
            sys.exit(1)
        rag_dataset = self._load_json(dataset_path, RagDataset)
        if rag_dataset is None:
            sys.exit(1)
        retriever = self._init_retriever(processed_dir)
        if retriever is None:
            sys.exit(1)

        ssr: StudentSearchResults = retriever.dataset_retrieve(rag_dataset, k)
        path_to_save = self._save_json(ssr, save_directory,
                                       Path(dataset_path).name)
        if path_to_save is None:
            sys.exit(1)
        print(f"Search results saved under '{path_to_save}'")

    def answer(self, query: str, k: int = 10,
               processed_dir: str | Path = Paths.PROCESSED) -> None:
        """Retrieve sources and generate a model answer for one query.

        Args:
            query: Question to answer.
            k: Maximum number of sources to retrieve.
            processed_dir: Directory containing processed retrieval data.
        """
        if not self._valid_k(k):
            sys.exit(1)
        retriever = self._init_retriever(processed_dir)
        if retriever is None:
            sys.exit(1)
        query = str(query)
        sources: list[MinimalSource] = retriever.single_retrieve(query, k)
        if not sources:
            print(f"Query: {query}")
            print(f"Answer: {NO_SOURCE_ANSWER}")
            return
        search_results = MinimalSearchResults(
            question_id=str(uuid.uuid4()),
            question=query,
            retrieved_sources=sources
        )
        generator = Generator()
        answer: MinimalAnswer = generator.single_answer(search_results)
        print(f"Query: {answer.question}")
        print(f"Answer: {answer.answer}")
        print("Source(s):")
        for source in answer.retrieved_sources:
            print(f"{source.file_path} [{source.first_character_index}:"
                  f"{source.last_character_index}]")

    def answer_dataset(self, student_search_results_path: str, save_directory:
                       str | Path = Paths.SEARCH_RESULTS_AND_ANSWERS
                       ) -> None:
        """Generate answers for a saved search-results dataset.

        Args:
            student_search_results_path: Path to the JSON search-results file.
            save_directory: Directory where answer results are saved.
        """
        ssr = self._load_json(student_search_results_path,
                              StudentSearchResults)
        if ssr is None:
            sys.exit(1)
        print(f"Loaded {len(ssr.search_results)} questions")
        if ssr.search_results:
            ssra: StudentSearchResultsAndAnswer = (
                Generator().dataset_answer(ssr))
        else:
            ssra = StudentSearchResultsAndAnswer(search_results=[], k=ssr.k)
        path_to_save = self._save_json(ssra, save_directory,
                                       Path(student_search_results_path).name)
        if path_to_save is None:
            sys.exit(1)
        print(f"Saved student_search_results_and_answer to "
              f"'{path_to_save}'")

    def _calculate_iou(self, start1: int, end1: int, start2: int, end2: int
                       ) -> float:
        """Calculate the intersection-over-union of two character ranges.

        Args:
            start1: Starting character index of the first range.
            end1: Ending character index of the first range.
            start2: Starting character index of the second range.
            end2: Ending character index of the second range.

        Returns:
            The range intersection divided by its union, or zero for no
            overlap.
        """
        intersection = max(0, min(end1, end2) - max(start1, start2))
        union = max(end1, end2) - min(start1, start2)
        return intersection / union if union > 0 else 0.0

    def _get_recall(self, search_results: StudentSearchResults,
                    rag: RagDataset, k: int) -> float:
        """Calculate recall@k with the official evaluation definition.

        For each question, recall is the share of its expected sources that
        overlap (IoU >= 0.05, same file) one of the top-k retrieved sources.
        The result is the mean over the evaluated questions.

        Args:
            search_results: Search results produced for the dataset.
            rag: Dataset containing expected answered sources.
            k: Number of retrieved sources taken into account.

        Returns:
            The mean recall@k, or 0.0 if no question can be evaluated.
        """
        qst_dict = {qst.question_id: qst for qst in rag.rag_questions}
        total = 0.0
        evaluated = 0
        for search_result in search_results.search_results:
            q = qst_dict.get(search_result.question_id)
            if not isinstance(q, AnsweredQuestion) or not q.sources:
                continue
            evaluated += 1
            retrieved = search_result.retrieved_sources[:k]
            found = sum(
                any(s.file_path == expected.file_path
                    and self._calculate_iou(
                        s.first_character_index, s.last_character_index,
                        expected.first_character_index,
                        expected.last_character_index) >= 0.05
                    for s in retrieved)
                for expected in q.sources)
            total += found / len(q.sources)
        return total / evaluated if evaluated else 0.0

    def evaluate(self, student_search_results_path: str | Path,
                 dataset_path: str | Path
                 ) -> None:
        """Evaluate retrieval results against an answered dataset.

        Args:
            student_search_results_path: Path to the saved search-results JSON.
            dataset_path: Path to the RAG dataset JSON.
        """
        search_results = self._load_json(student_search_results_path,
                                         StudentSearchResults)
        if search_results is None:
            sys.exit(1)
        rag = self._load_json(dataset_path, RagDataset)
        if rag is None:
            sys.exit(1)

        answered_ids = {q.question_id for q in rag.rag_questions
                        if isinstance(q, AnsweredQuestion) and q.sources}
        total_qst = sum(r.question_id in answered_ids
                        for r in search_results.search_results)
        if total_qst == 0:
            print("No valid questions found to evaluate: the search results "
                  "and the answered dataset share no question with sources.")
            sys.exit(1)

        print(f"Evaluation results for {total_qst} questions")
        print("====================================")
        for k in [k for k in RECALL_KS if k <= search_results.k]:
            recall = self._get_recall(search_results, rag, k)
            print(f"Recall@{k}: {recall:.3f} ({recall * 100:.1f}%)")
