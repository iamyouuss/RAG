import os
from functools import lru_cache
from typing import Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from src.models import (MinimalAnswer, MinimalSource, StudentSearchResults,
                        MinimalSearchResults, StudentSearchResultsAndAnswer)

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 150
CONTEXT_TOKEN_BUDGET = 1200
NB_SOURCES = 3
# On CPU, batching is slower (padding, and every sequence waits for the
# longest answer), so questions are generated one at a time.
BATCH_SIZE = 1
# Using every logical core is slower on hybrid CPUs (performance and
# efficiency cores): fast cores wait for slow ones at each matrix product.
NUM_THREADS = max(1, (os.cpu_count() or 2) // 2)
REFUSAL_MARKERS = ("don't know", "do not know", "not mentioned",
                   "not provided", "does not provide", "do not provide",
                   "no information",
                   "cannot be determined", "not specified",
                   "not explicitly", "aren't explicitly",
                   "do not contain", "does not contain", "doesn't contain")
NO_SOURCE_ANSWER = "No relevant source was found to answer this question."
NOT_FOUND_ANSWER = "The retrieved sources do not contain this information."
SYSTEM_PROMPT = (
    "You answer questions about the vLLM codebase. Use only the "
    "information in the sources. Quote names (functions, flags, classes, "
    "environment variables) exactly as written. Answer directly in 1 or 2 "
    "short sentences of plain text and do not repeat yourself. "
    "If none of the sources contains the answer, do not guess: reply "
    f"exactly \"{NOT_FOUND_ANSWER}\""
)


@lru_cache(maxsize=256)
def read_file(file_path: str) -> str:
    """Read and cache the whole content of a corpus file.

    Args:
        file_path: Path of the file to read.

    Returns:
        The file content, or an empty string if it cannot be read.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return ""


class Generator():
    """Generate answers from retrieved source chunks with a causal LM."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Load the tokenizer and the model.

        Args:
            model_name: Hugging Face model name used for answer generation.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name,
                                                       padding_side="left")
        # from_pretrained already returns the model in evaluation mode.
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32)
        torch.set_num_threads(NUM_THREADS)

    def retrieve_chunk(self, source: MinimalSource) -> str:
        """Read the exact character range represented by a source.

        Args:
            source: Source metadata containing the file path and character
            range.

        Returns:
            The text content extracted from the source file.
        """
        content = read_file(source.file_path)
        return content[source.first_character_index:
                       source.last_character_index]

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Cut a text so that it fits in a number of tokens.

        Args:
            text: Text to truncate.
            max_tokens: Maximum number of tokens kept.

        Returns:
            The truncated text.
        """
        ids: list[int] = self.tokenizer.encode(text,
                                               add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        return str(self.tokenizer.decode(ids[:max_tokens]))

    def build_context(self, question: str, sources: list[MinimalSource]
                      ) -> list[dict[str, str]]:
        """Build a chat prompt with labelled sources under a token budget.

        Args:
            question: Question to answer.
            sources: Source chunks used as answer context, best first.

        Returns:
            A list of system and user chat messages.
        """
        blocks: list[str] = []
        remaining = CONTEXT_TOKEN_BUDGET
        for i, source in enumerate(sources, 1):
            if remaining <= 50:
                break
            chunk = self.truncate_to_tokens(self.retrieve_chunk(source),
                                            remaining)
            remaining -= len(self.tokenizer.encode(chunk,
                                                   add_special_tokens=False))
            blocks.append(f"[Source {i}] {source.file_path}\n"
                          f"```\n{chunk}\n```")
        user = ("Sources:\n" + "\n\n".join(blocks)
                + f"\n\nQuestion: {question}\n"
                "Answer the question using the sources above.")
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]

    def generate_batch(self, prompts: list[list[dict[str, str]]]
                       ) -> list[str]:
        """Generate answers for several chat prompts at once.

        Thinking mode is disabled and decoding is greedy, so answers are
        short and deterministic.

        Args:
            prompts: Chat prompts used as model input.

        Returns:
            One generated answer per prompt, in the same order.
        """
        texts = [self.tokenizer.apply_chat_template(
                     p, tokenize=False, add_generation_prompt=True,
                     enable_thinking=False) for p in prompts]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        answers: list[str] = self.tokenizer.batch_decode(
            new_tokens, skip_special_tokens=True)
        return [a.split("</think>")[-1].strip() for a in answers]

    @staticmethod
    def is_refusal(answer: str) -> bool:
        """Tell whether an answer says the sources lack the information.

        Args:
            answer: Generated answer.

        Returns:
            True if the answer looks like a refusal.
        """
        lowered = answer.lower()
        return not lowered or any(m in lowered for m in REFUSAL_MARKERS)

    def answer_all(self, results: list[MinimalSearchResults]) -> list[str]:
        """Answer a list of questions in batches, with a refusal fallback.

        Questions are sorted by prompt length so each batch holds prompts
        of similar size. Questions answered with a refusal are asked again
        with the next sources; if they still refuse, they get a fixed
        "not found" answer instead of a guess. Empty questions or questions
        without sources get a fixed answer and never reach the model.

        Args:
            results: Search results to answer.

        Returns:
            One answer per search result, in the input order.
        """
        answers: list[str] = [NO_SOURCE_ANSWER] * len(results)
        todo = [i for i, r in enumerate(results)
                if r.question.strip() and r.retrieved_sources]
        prompts = [self.build_context(results[i].question,
                                      results[i].retrieved_sources[
                                          :NB_SOURCES])
                   for i in todo]
        for i, answer in zip(todo, self._run_batches(prompts,
                                                     "Answering questions")):
            answers[i] = answer

        retry = [i for i in todo if self.is_refusal(answers[i])
                 and len(results[i].retrieved_sources) > NB_SOURCES]
        if retry:
            retry_prompts = [self.build_context(
                results[i].question,
                results[i].retrieved_sources[NB_SOURCES:2 * NB_SOURCES])
                for i in retry]
            retry_answers = self._run_batches(retry_prompts,
                                              "Retrying refusals")
            for i, answer in zip(retry, retry_answers):
                if not self.is_refusal(answer):
                    answers[i] = answer
        for i in todo:
            if self.is_refusal(answers[i]):
                answers[i] = NOT_FOUND_ANSWER
        return answers

    def _run_batches(self, prompts: list[list[dict[str, str]]],
                     desc: str) -> list[str]:
        """Run generation over prompts grouped in length-sorted batches.

        Args:
            prompts: Chat prompts to answer.
            desc: Progress bar label.

        Returns:
            One answer per prompt, in the input order.
        """
        order = sorted(range(len(prompts)),
                       key=lambda i: len(prompts[i][1]["content"]))
        answers: list[str] = [""] * len(prompts)
        with tqdm(total=len(prompts), desc=desc, unit="question") as bar:
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start:start + BATCH_SIZE]
                outputs = self.generate_batch([prompts[i] for i in batch])
                for i, answer in zip(batch, outputs):
                    answers[i] = answer
                bar.update(len(batch))
        return answers

    def single_answer(self, search_results: MinimalSearchResults
                      ) -> MinimalAnswer:
        """Generate one answer from a set of search results.

        Args:
            search_results: Retrieved sources and question metadata.

        Returns:
            The answer together with question and source metadata.
        """
        answer = self.answer_all([search_results])[0]
        return MinimalAnswer(
            question_id=search_results.question_id,
            question=search_results.question,
            retrieved_sources=search_results.retrieved_sources,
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
        results = student_search_results.search_results
        answers = self.answer_all(results)
        return StudentSearchResultsAndAnswer(
            search_results=[MinimalAnswer(
                question_id=r.question_id,
                question=r.question,
                retrieved_sources=r.retrieved_sources,
                answer=a) for r, a in zip(results, answers)],
            k=student_search_results.k)
