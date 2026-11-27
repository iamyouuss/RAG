from .models import MinimalSource
from .Indexer import Indexer
from chonkie import CodeChunker, OverlapRefinery, RecursiveChunker
from pathlib import Path


class Chunker():
    def __init__(self, max_chunk_size: int, indexer: Indexer) -> None:
        self.counter: int = 1
        self.max_chunk_size: int = max_chunk_size
        self.overlap: int = min(200, self.max_chunk_size // 4)
        self.chunk_size: int = max(1, self.max_chunk_size - self.overlap)
        self.sources: dict[str, MinimalSource] = {}
        self.indexer = indexer

        self.code_chunker: CodeChunker = CodeChunker(
            language="python",
            tokenizer="character",
            chunk_size=self.chunk_size
        )

        self.text_chunker: RecursiveChunker = RecursiveChunker().from_recipe(
            name="markdown",
            tokenizer="character",
            chunk_size=self.chunk_size
        )

        self.overlap_refinery: OverlapRefinery | None = None
        if self.overlap > 0:
            self.overlap_refinery: OverlapRefinery = OverlapRefinery(
                    tokenizer="character",
                    context_size=self.overlap,
                    method="suffix",
                    merge=True
            )

    def add_source(self, file_path: str, chunked_content: str,
                   start: int, end: int) -> None:
        chunk = MinimalSource(
            file_path=file_path,
            first_character_index=start,
            last_character_index=end
        )
        chunk_nb = f"chunk_{self.counter}"
        self.sources[chunk_nb] = chunk
        self.counter += 1
        self.indexer.index_source(chunked_content, chunk_nb)

    def chunking(self, file_path: str, content: str, code: bool) -> None:
        if code:
            chunks = self.code_chunker(content)
        else:
            chunks = self.text_chunker.chunk(content)

        refined_chunks = self.overlap_refinery(
            chunks) if self.overlap_refinery is not None else chunks

        content_len = len(content)
        for chunk in refined_chunks:
            if chunk.end_index - chunk.start_index != len(chunk.text):
                chunk.end_index = min(content_len,
                                      chunk.start_index + len(chunk.text))
            if chunk.end_index <= chunk.start_index:
                continue

            if chunk.end_index - chunk.start_index > self.max_chunk_size:
                start = chunk.start_index
                end = min(chunk.end_index, start + self.chunk_size)
                while start < end:
                    self.add_source(file_path, content[start:end], start, end)
                    if end >= chunk.end_index:
                        break
                    start = max(start + 1, end - self.overlap
                                ) if self.overlap > 0 else end
                    end = min(chunk.end_index, start + self.chunk_size)
                continue
            self.add_source(
                file_path,
                chunk.text,
                chunk.start_index,
                chunk.end_index
            )

    def chunk_file(self, file_path: str) -> None:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            length = len(content)
        except OSError:
            print(f"Cannot open file '{file_path}'")
            return
        if length == 0:
            return
        if length <= self.max_chunk_size:
            self.add_source(file_path, content[0: length], 0, length)
        else:
            match Path(file_path).suffix.lower():
                case ".py":
                    self.chunking(file_path, content, True)
                case ".txt" | ".md":
                    self.chunking(file_path, content, False)
