import subprocess
import uuid

from .Indexer import Indexer
from .Chunker import Chunker
from .Retriever import Retriever
from .Generator import Generator
from .models import (AnsweredQuestion, MinimalAnswer, MinimalSearchResults,
                     MinimalSource, Paths, RagDataset, StudentSearchResults,
                     StudentSearchResultsAndAnswer, Colors as c)
from pathlib import Path
from pydantic import ValidationError
import os
import json
from tqdm import tqdm


class CLI():
    def __init__(self) -> None:
        self.files_path: list[str]

    def init_retriever(self, processed_dir: str) -> Retriever | None:
        try:
            retriever = Retriever(Path(processed_dir))
            return retriever
        except FileNotFoundError:
            print("Cannot accessed processed data for retrieving. "
                  "Did you launched 'index' command ?")
            return None

    def process_data(self, path_to_raw: str) -> None:
        self.files_path = []
        for root, _, files in os.walk(path_to_raw):
            for file in files:
                if file.endswith((".txt", ".md", ".py")):
                    file_path = os.path.join(root, file)
                    self.files_path.append(file_path)

    def index(self, max_chunk_size: int = 2000, raw_dir: str | Path = Paths.RAW,
              processed_dir: str | Path = Paths.PROCESSED) -> None:
        if not os.path.exists(raw_dir):
            print("Error: Raw data directory not found")
            return
        self.process_data(raw_dir)

        if max_chunk_size <= 0:
            print(f"Invalid value for max_chunk_size: {max_chunk_size}. "
                  "It should be superior to 0.")
            return
        indexer = Indexer()
        chunker = Chunker(max_chunk_size, indexer)

        for file_path in tqdm(self.files_path,
                              desc="Indexing raw data", unit="file"):
            chunker.chunk_file(file_path)
        print(f"Indexed data and saved under '{processed_dir}'")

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
        except FileNotFoundError as e:
            print(f"Error occurred while saving index and sources: {e}")

    def search(self, query: str, k: int = 10,
               processed_dir: str | Path = Paths.PROCESSED) -> None:
        retriever = self.init_retriever(processed_dir)
        if retriever is None:
            return
        sources = retriever.single_retrieve(query, k)
        for source in sources:
            print(f"{source.file_path} [{source.first_character_index}:"
                  f"{source.last_character_index}]")

    def search_dataset(self, dataset_path: str, k: int = 10,
                       save_directory: str | Path = Paths.SEARCH_RESULTS,
                       processed_dir: str | Path = Paths.PROCESSED) -> None:
        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                questions = json.load(f)
                rag_dataset = RagDataset(**questions)
        except FileNotFoundError as e:
            print(f"Cannot open file {dataset_path}: {e}")
            return
        except ValidationError as e:
            print(f"Error occurred while loading dataset: {e}")
            return
        except json.JSONDecodeError:
            print("Error: wrong json format provided")
            return

        retriever = self.init_retriever(processed_dir)
        if retriever is None:
            return

        try:
            ssr: StudentSearchResults = retriever.dataset_retrieve(
                rag_dataset, k)
            save_dir = Path(save_directory)
            path_to_save = save_dir / Path(dataset_path).name
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(path_to_save, "w", encoding="utf-8") as f:
                json.dump(ssr.model_dump(), f, indent=4)
            print(f"Search results saved under '{path_to_save}'")
        except FileNotFoundError as e:
            print(f"Error occurred while saving search results: {e}")

    def answer(self, query: str, k: int = 10,
               processed_dir: str | Path = Paths.PROCESSED) -> None:
        retriever = self.init_retriever(processed_dir)
        if retriever is None:
            return
        sources: list[MinimalSource] = retriever.single_retrieve(query, k)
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

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str | Path = Paths.SEARCH_RESULTS_AND_ANSWERS
                       ) -> None:
        try:
            with open(student_search_results_path, 'r', encoding="utf-8") as f:
                results = json.load(f)
                ssr = StudentSearchResults(**results)
        except FileNotFoundError as e:
            print(f"Cannot open file {student_search_results_path}: {e}")
            return
        except ValidationError as e:
            print(f"Error occurred while loading search results: {e}")
            return
        except json.JSONDecodeError:
            print("Error: wrong json format provided")
            return

        generator = Generator()
        try:
            ssra: StudentSearchResultsAndAnswer = generator.dataset_answer(ssr)
            save_dir = Path(save_directory)
            path_to_save = save_dir / Path(student_search_results_path).name
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(path_to_save, "w", encoding="utf-8") as f:
                json.dump(ssra.model_dump(), f, indent=4)
        except FileNotFoundError as e:
            print(f"Error occurred while saving search results and anwers:{e}")

    def calculate_iou(self, start1: int, end1: int, start2: int, end2: int
                      ) -> float:
        intersection = max(0, min(end1, end2) - max(start1, start2))
        union = max(end1, end2) - min(start1, start2)
        return intersection / union if union > 0 else 0.0

    def get_recall(self, search_results: StudentSearchResults, rag: RagDataset
                   ) -> float:
        qst_dict = {qst.question_id: qst for qst in rag.rag_questions}
        found = 0
        total_qst = len(search_results.search_results)
        for search_result in tqdm(search_results.search_results,
                                  desc="Analysing retrieval quality",
                                  unit="question"):
            q = qst_dict.get(search_result.question_id)
            if not isinstance(q, AnsweredQuestion):
                continue
            expected_source = q.sources[0]
            for s in search_result.retrieved_sources:
                if s.file_path == expected_source.file_path:
                    if self.calculate_iou(
                        s.first_character_index, s.last_character_index,
                        expected_source.first_character_index,
                        expected_source.last_character_index
                    ) >= 0.05:
                        found += 1
                        break
        return (found / total_qst)

    def evaluate(self, student_search_results_path: str, dataset_path: str
                 ) -> None:
        try:
            with open(student_search_results_path, "r", encoding="utf-8") as f:
                content = json.load(f)
                search_results = StudentSearchResults(**content)
        except FileNotFoundError:
            print(f"Error: File '{student_search_results_path}' not found")
            return
        except ValidationError:
            print("Error: wrong data format provided")
            return
        except json.JSONDecodeError:
            print("Error: wrong json format provided")
            return
        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                content = json.load(f)
                rag = RagDataset(**content)
        except FileNotFoundError:
            print(f"Error: File '{dataset_path}' not found")
            return
        except ValidationError:
            print("Error: wrong data format provided")
            return
        except json.JSONDecodeError:
            print("Error: wrong json format provided")
            return

        total_qst = len(search_results.search_results)
        recall = self.get_recall(search_results, rag)

        if total_qst > 0:
            print(f"Evaluation results for {total_qst} questions")
            print("====================================")
            print(f"Recall@{search_results.k}: {recall:.2f} ({recall * 100:.2f}%)")
        else:
            print("No valid questions found to evaluate.")

    def run_full_pipeline(self) -> None:
        width = 70
        print("=" * width)
        print(f"{c.yellow}"
              + " VLLM RAG PIPELINE - FULL EXECUTION ".center(width, "=")
              + f"{c.reset}")
        print("=" * width + "\n")

        print(f"{c.blue}[1/4] INDEXING RAW DATA{c.reset}")
        self.index()
        print()

        datasets = {"Docs": Paths.DOCS_FILE, "Code": Paths.CODE_FILE}

        print(f"{c.blue}[2/4] RETRIEVING SOURCES{c.reset}")
        for label, filename in datasets.items():
            print(f"> Processing {label} dataset...")
            self.search_dataset(dataset_path=Paths.UNANSWERED / filename)
            print()

        print(f"{c.blue}[3/4] INTERNAL EVALUATION{c.reset}")
        for label, filename in datasets.items():
            print(f"[{label}]")
            self.evaluate(
                student_search_results_path=Paths.SEARCH_RESULTS / filename,
                dataset_path=Paths.ANSWERED / filename
                )
            print()

        print(f"{c.blue}[4/4] OFFICIAL MOULINETTE EVALUATION{c.reset}")
        for label, filename in datasets.items():
            print(f"[{label}]")
            results_docs = subprocess.run([
                "./moulinette", "evaluate_student_search_results",
                Paths.SEARCH_RESULTS / filename,
                Paths.ANSWERED / filename,
                "--k", "10",
                "--max_context_length", "2000"
            ], capture_output=True, text=True)
            print(results_docs.stdout)

        print("=" * width)
        print(f"{c.green}"
              + " PIPELINE COMPLETED ".center(width, "=")
              + f"{c.reset}")
        print("=" * width)
