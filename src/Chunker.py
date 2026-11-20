from .models import MinimalSource
from .Indexer import Indexer
from chonkie import CodeChunker

CODE_SECTIONS = ["\n\n", "\ndef ", "class ", "\n"]
MD_SECTIONS = ["\n#", "\n##", "\n###", "\n\n", ". ", "\n", " "]


class Chunker():
    def __init__(self, chunk_size: int, indexer: Indexer) -> None:
        self.counter: int = 1
        self.chunk_size: int = chunk_size - 30
        self.sources: dict[str, MinimalSource] = {}
        self.indexer = indexer

    def add_source(self, file_path: str, chunked_content: str,
                   start: int, end: int) -> None:
        chunk = MinimalSource(file_path=file_path,
                              first_character_index=start,
                              last_character_index=end)
        chunk_nb = f"chunk_{self.counter}"
        self.sources[chunk_nb] = chunk
        self.counter += 1
        self.indexer.index_source(chunked_content, chunk_nb)

    def code_chunking(self, file_path: str, content: str, length: int) -> None:
        chonker = CodeChunker(language="python",
                              tokenizer="character",
                              chunk_size=self.chunk_size)
        chunks = chonker(content)
        for chunk in chunks:
            self.add_source(
                file_path,
                chunk.text,
                chunk.start_index,
                chunk.end_index
            )

    def text_chunking(self, file_path: str, content: str, length: int) -> None:
        start = 0
        overlap = min(200, self.chunk_size // 4)

        while start < length:
            end = min(start + self.chunk_size, length)

            if end == length:
                self.add_source(file_path, content[start:end], start, end)
                break

            split_point = -1
            min_split = start + (self.chunk_size // 2)

            for sep in MD_SECTIONS:
                pos = content.rfind(sep, min_split, end)
                if pos != -1:
                    if sep.startswith("\n#"):
                        split_point = pos + 1
                    else:
                        split_point = pos + len(sep)
                    break

            if split_point == -1:
                split_point = end

            self.add_source(file_path, content[start:split_point],
                            start, split_point)
            start = max(split_point - overlap, start + 1)

    def chunk_file(self, file_path: str) -> None:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            length = len(content)
        except FileNotFoundError:
            print(f"Cannot open file '{file_path}'")
            return
        if length == 0:
            return
        if length <= self.chunk_size:
            self.add_source(file_path, content[0: length], 0, length)
        else:
            match file_path.split(".")[-1]:
                case "py":
                    self.code_chunking(file_path, content, length)
                case "txt" | "md":
                    self.text_chunking(file_path, content, length)
