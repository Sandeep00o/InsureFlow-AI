"""Okapi BM25 sparse keyword retrieval tailored for insurance terminology."""

from collections import Counter
import math
import re
from typing import Sequence


STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "has", "have", "how", "in", "is", "it", "its", "of",
        "on", "or", "shall", "that", "the", "their", "this", "to", "was",
        "were", "what", "when", "where", "which", "who", "why", "will", "with",
    }
)


def tokenize_insurance_text(text: str) -> list[str]:
    """Tokenize text while preserving insurance codes, numbers, and compound hyphenated terms."""
    if not text:
        return []
    lowered = text.lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.,/%-][a-z0-9]+)*%?", lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip(".,/%-")
        if not cleaned or cleaned in STOPWORDS:
            continue
        tokens.append(tok)
        if tok != cleaned:
            tokens.append(cleaned)
        # Emit sub-tokens for hyphenated, slash-separated, or comma-formatted numbers (e.g. free-look, 5,00,000)
        if any(sep in cleaned for sep in ("-", "/", ",")):
            parts = [p for p in re.split(r"[-/,]+", cleaned) if p and p not in STOPWORDS]
            if len(parts) > 1:
                tokens.extend(parts)
            # Also emit comma-stripped numeric form (e.g. 5,00,000 -> 500000)
            if "," in cleaned and cleaned.replace(",", "").isdigit():
                tokens.append(cleaned.replace(",", ""))
    return tokens


class BM25Index:
    """In-memory Okapi BM25 scorer over an eligible subset of document chunks."""

    def __init__(
        self,
        corpus_texts: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus_texts)
        self.doc_tokens: list[list[str]] = [tokenize_insurance_text(t) for t in corpus_texts]
        self.doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lengths: list[int] = [len(toks) for toks in self.doc_tokens]
        self.avg_doc_len = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count > 0 else 0.0
        )

        df: Counter[str] = Counter()
        for freq_map in self.doc_freqs:
            for term in freq_map:
                df[term] += 1

        self.idf: dict[str, float] = {}
        for term, count in df.items():
            # Robertson / Lucene-safe positive IDF smoothing
            self.idf[term] = math.log(1.0 + (self.doc_count - count + 0.5) / (count + 0.5))

    def score_all(self, query: str) -> list[float]:
        """Compute BM25 score for every document in the eligible corpus."""
        if self.doc_count == 0:
            return []
        query_terms = tokenize_insurance_text(query)
        if not query_terms:
            return [0.0] * self.doc_count

        scores = [0.0] * self.doc_count
        avg_dl = self.avg_doc_len or 1.0

        for term in query_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, freq_map in enumerate(self.doc_freqs):
                tf = freq_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lengths[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        return scores

    def rank(self, query: str, top_n: int = 20) -> list[tuple[int, float]]:
        """Return top_n (doc_index, score) pairs with strictly positive BM25 scores."""
        if top_n <= 0 or self.doc_count == 0:
            return []
        scores = self.score_all(query)
        ranked = [(idx, sc) for idx, sc in enumerate(scores) if sc > 0.0]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_n]
