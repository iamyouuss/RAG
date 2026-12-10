import os

import torch
from transformers import pipeline
from tqdm import tqdm

from src.models import (MinimalAnswer, MinimalSource, StudentSearchResults,
                        MinimalSearchResults, StudentSearchResultsAndAnswer)

MODEL_NAME = "Qwen/Qwen3-0.6B"
NB_SOURCES = 3
MAX_CONTEXT_CHARS = 4500
MAX_NEW_TOKENS = 150
NO_SOURCE_ANSWER = "No relevant source was found to answer this question."
NOT_FOUND_ANSWER = "The retrieved sources do not contain this information."
REFUSAL_WORDS = ("don't know", "not mentioned", "not provided",
                 "not specified", "not explicitly", "no information",
                 "do not contain", "does not contain", "does not provide")
SYSTEM_PROMPT = (
    "You answer questions about the vLLM codebase. Use only the "
    "information in the sources. Quote names (functions, flags, classes, "
    "environment variables) exactly as written. Answer directly in 1 or 2 "
    "short sentences of plain text and do not repeat yourself. "
    "If none of the sources contains the answer, do not guess: reply "
    f"exactly \"{NOT_FOUND_ANSWER}\""
)


class Generator():
    """Generate answers from retrieved source chunks using a text-generation
        model.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Initialize the text-generation pipeline.

        Args:
            model_name: Hugging Face model name used for answer generation.
        """
        # Using half of the cores is faster on CPUs that mix fast and slow
        # cores: with all of them, the fast cores wait for the slow ones.
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        self.pipe = pipeline("text-generation", model=model_name,
                             dtype=torch.float32)

    def retrieve_chunk(self, source: MinimalSource) -> str:
        """Read the exact character range represented by a source.

        Args:
            source: Source metadata containing the file path and character
            range.

        Returns:
            The text content extracted from the source file, or an empty
            string if the file cannot be read.
        """
        start = source.first_character_index
        end = source.last_character_index
        try:
            with open(source.file_path, "r", encoding="utf-8") as f:
                return f.read()[start:end]
        except (OSError, UnicodeDecodeError):
            return ""

    def build_context(self, question: str, sources: list[MinimalSource]
                      ) -> list[dict[str, str]]:
        """Build a chat prompt containing the sources and the question.

        Args:
            question: Question to answer.
            sources: Source chunks used as answer context.

        Returns:
            A list of system and user chat messages.
        """
        context = "\n\n".join(
            f"[Source {i}] {s.file_path}\n```\n{self.retrieve_chunk(s)}\n```"
            for i, s in enumerate(sources, 1))
        context = context[:MAX_CONTEXT_CHARS]
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Sources:\n{context}\n\nQuestion: {question}\n"
                "Answer the question using the sources above.")}
        ]

    def generate(self, prompt: list[dict[str, str]]) -> str:
        """Generate a short answer for a chat prompt.

        Args:
            prompt: Chat messages used as model input.

        Returns:
            The generated answer text.
        """
        output = self.pipe(
            prompt,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None, top_p=None, top_k=None,
            repetition_penalty=1.1,
            tokenizer_encode_kwargs={"enable_thinking": False})
        text = str(output[0]["generated_text"][-1]["content"])
        return text.split("</think>")[-1].strip()

    def is_refusal(self, answer: str) -> bool:
        """Tell whether an answer says the sources lack the information.

        Args:
            answer: Generated answer.

        Returns:
            True if the answer is empty or looks like a refusal.
        """
        answer = answer.lower()
        return not answer or any(word in answer for word in REFUSAL_WORDS)

    def single_answer(self, search_results: MinimalSearchResults
                      ) -> MinimalAnswer:
        """Generate one answer from a set of search results.

        The first sources are tried first. If the model says they do not
        contain the answer, the next sources are tried once.

        Args:
            search_results: Retrieved sources and question metadata.

        Returns:
            The answer together with question and source metadata.
        """
        question = search_results.question
        sources = search_results.retrieved_sources
        if not question.strip() or not sources:
            answer = NO_SOURCE_ANSWER
        else:
            answer = self.generate(
                self.build_context(question, sources[:NB_SOURCES]))
            if self.is_refusal(answer) and len(sources) > NB_SOURCES:
                answer = self.generate(self.build_context(
                    question, sources[NB_SOURCES:2 * NB_SOURCES]))
            if self.is_refusal(answer):
                answer = NOT_FOUND_ANSWER
        return MinimalAnswer(
            question_id=search_results.question_id,
            question=question,
            retrieved_sources=sources,
            answer=answer
        )

    def dataset_answer(self, student_search_results: StudentSearchResults
                       ) -> StudentSearchResultsAndAnswer:
        """Generate answers for every question in search results.

        Args:
            student_search_results: Search results for all dataset questions.

        Returns:
            Search results enriched with generated answers.
        """
        ssra = StudentSearchResultsAndAnswer(search_results=[],
                                             k=student_search_results.k)
        for search_result in tqdm(student_search_results.search_results,
                                  desc="Answering dataset questions",
                                  unit="question"):
            ssra.search_results.append(self.single_answer(search_result))
        return ssra
