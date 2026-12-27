"""Cari potongan dokumentasi C++ melalui vektor TF-IDF lokal."""

import re
from collections import Counter
from functools import cache
from math import log, sqrt
from pathlib import Path
from typing import TypedDict


DOCUMENT_PATH = Path(__file__).resolve().parent / "data" / "cpp_knowledge.txt"
TERMS = re.compile(r"\b(?:c\+\+|\w{2,})")
COMMON_WORDS = {
    "ada", "aja", "aku", "apa", "atau", "bisa", "cara", "cuma", "dan", "dari",
    "dengan", "di", "gimana", "gue", "ini", "itu", "jadi", "kalau", "ke", "kenapa",
    "kok", "lo", "misalnya", "pada", "saat", "untuk", "yang",
}


class Chunk(TypedDict):
    title: str
    text: str
    sources: tuple[str, ...]


class SearchHit(Chunk):
    score: float


def read_chunks(path: Path) -> list[Chunk]:
    """Jadikan setiap judul `##` satu chunk dan sertakan sumbernya."""
    document = path.read_text(encoding="utf-8")
    chunks: list[Chunk] = []
    for section in re.split(r"(?m)^## ", document)[1:]:
        title, _, body = section.partition("\n")
        text, _, sources_block = body.partition("\nSumber\n")
        sources = tuple(sources_block.split())
        if not title.strip() or not text.strip() or not sources:
            raise ValueError(f"Bagian {title!r} perlu judul, isi, dan sumber.")
        chunks.append({"title": title.strip(), "text": text.strip(), "sources": sources})
    if not chunks:
        raise ValueError("Dokumen perlu setidaknya satu bagian berjudul '## '.")
    return chunks


def term_counts(text: str) -> Counter[str]:
    return Counter(term for term in TERMS.findall(text.casefold()) if term not in COMMON_WORDS)


def make_vector(counts: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    """Bobot naik jika kata sering muncul di sini dan jarang di chunk lain."""
    weights = {term: (1 + log(count)) * idf[term] for term, count in counts.items() if term in idf}
    length = sqrt(sum(weight ** 2 for weight in weights.values()))
    if not length:
        return {}
    return {term: weight / length for term, weight in weights.items()}


@cache
def build_index() -> tuple[dict[str, float], list[tuple[Chunk, dict[str, float]]]]:
    """Baca TXT dan siapkan vektornya sekali per proses Python."""
    chunks = read_chunks(DOCUMENT_PATH)
    chunk_counts = [term_counts(f"{chunk['title']}\n{chunk['text']}") for chunk in chunks]
    document_frequency = Counter(term for counts in chunk_counts for term in counts)
    idf = {
        term: 1 + log((1 + len(chunks)) / (1 + frequency))
        for term, frequency in document_frequency.items()
    }
    return idf, [(chunk, make_vector(counts, idf)) for chunk, counts in zip(chunks, chunk_counts)]


def search_documentation(query: str, top_k: int = 2) -> list[SearchHit]:
    """Ambil chunk dengan skor kemiripan tertinggi beserta sumbernya."""
    if not query.strip() or top_k < 1:
        return []
    idf, index = build_index()
    query_vector = make_vector(term_counts(query), idf)
    hits: list[SearchHit] = []
    for chunk, vector in index:
        # Kedua vektor sudah dinormalisasi, jadi dot product memberi cosine similarity.
        score = sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
        if score > 0:
            hits.append({**chunk, "score": score})
    hits.sort(key=lambda hit: hit["score"], reverse=True)
    return hits[:top_k]
