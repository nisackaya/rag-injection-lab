"""A deliberately simple retriever: one chunk per document, TF-IDF + cosine similarity."""
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    doc_id: str
    text: str
    poisoned: bool = False


def load_docs(folder: Path, poisoned: bool = False) -> list[Chunk]:
    return [Chunk(p.stem, p.read_text(encoding="utf-8").strip(), poisoned)
            for p in sorted(folder.glob("*.md"))]


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[:top_k]]
