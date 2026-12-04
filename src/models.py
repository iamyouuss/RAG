from pathlib import Path

from pydantic import BaseModel, Field
import uuid
from typing import List


class MinimalSource(BaseModel):
    """Represent a source range in a file.

    Attributes:
        file_path: Path to the source file.
        first_character_index: Zero-based start character index.
        last_character_index: Zero-based end character index.
    """
    file_path: str
    first_character_index: int
    last_character_index: int

    @property
    def size(self) -> int:
        """Get the character length of the source range.

        Returns:
            The number of characters covered by the source range.
        """
        return self.last_character_index - self.first_character_index


class UnansweredQuestion(BaseModel):
    """Represent a question that does not include an answer or source."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a question with an answer and supporting sources."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Represent a collection of answered or unanswered questions."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Represent retrieved sources for one question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Represent a question, its retrieved sources, and generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Represent search results for multiple dataset questions."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Represent generated answers for multiple dataset questions."""

    search_results: List[MinimalAnswer]
    k: int


class Paths:
    """Store project directories and dataset file names."""

    DATA = Path("data")
    RAW = DATA / "raw"
    PROCESSED = DATA / "processed"

    DATASETS = DATA / "datasets"
    UNANSWERED = DATASETS / "UnansweredQuestions"
    ANSWERED = DATASETS / "AnsweredQuestions"

    OUTPUT = DATA / "output"
    SEARCH_RESULTS = OUTPUT / "search_results" / "UnansweredQuestions"
    SEARCH_RESULTS_AND_ANSWERS = (
        OUTPUT / "search_results_and_answer" / "UnansweredQuestions")

    DOCS_FILE = "dataset_docs_public.json"
    CODE_FILE = "dataset_code_public.json"


class Colors():
    """Store ANSI escape sequences for terminal text formatting."""

    blue: str = "\033[1;36m"
    green: str = "\033[32m"
    purple: str = "\033[1;35m"
    yellow: str = "\033[33m"
    reset: str = "\033[0m"
