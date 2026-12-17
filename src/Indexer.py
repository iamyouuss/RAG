from collections import defaultdict
import re

TOKEN_PATTERN = re.compile(r"\w+")
ENGLISH_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "did", "do",
    "does", "doing", "don", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she",
    "should", "so", "some", "such", "t", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "you", "your", "yours", "yourself", "yourselves"
}


class Indexer():
    """Build an inverted index from source text chunks."""

    def __init__(self) -> None:
        """Initialize an empty inverted index."""
        self.index: defaultdict[
            str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))

    def clean_content(self, content: str) -> list[str]:
        """Normalize content, split identifiers and remove English stop words.

        A word containing underscores is kept whole and its parts are added
        too: "load_lora_adapter" gives "load_lora_adapter", "load", "lora"
        and "adapter".

        Args:
            content: Text content to tokenize and clean.

        Returns:
            A list of normalized words that are not stop words.
        """
        words = []
        for token in TOKEN_PATTERN.findall(content.lower()):
            words.append(token)
            if "_" in token:
                words.extend(part for part in token.split("_") if part)
        return [word for word in words if word not in ENGLISH_STOP_WORDS]

    def index_source(self, content: str, chunk_nb: str) -> None:
        """Add a chunk's word frequencies to the inverted index.

        Args:
            content: Text content of the source chunk.
            chunk_nb: Identifier assigned to the source chunk.
        """
        for word in self.clean_content(content):
            self.index[word][chunk_nb] += 1
