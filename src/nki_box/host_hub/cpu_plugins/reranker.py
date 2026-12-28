# SPDX-License-Identifier: Apache-2.0
"""Lightweight Host-CPU BM25 + TF-IDF Cosine Cross-Reranker (0 GiB HBM3e)."""

from __future__ import annotations

import math
import re
import time
from collections import Counter, deque
from dataclasses import dataclass

from nki_box.contracts.telemetry import CPUPluginMetric

_TOKEN_RE = re.compile(r"[a-z0-9\u00c0-\u1ef9]+", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _percentile(samples: deque[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


@dataclass(frozen=True)
class RerankResult:
    index: int
    document: str
    score: float
    bm25_score: float
    cosine_score: float


class CPUReranker:
    """Zero-HBM lexical BM25 + TF-IDF cosine hybrid reranker executing on Host CPU."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        k1: float = 1.5,
        b: float = 0.75,
        bm25_weight: float = 0.65,
    ) -> None:
        self.enabled = enabled
        self.k1 = k1
        self.b = b
        self.bm25_weight = bm25_weight
        self._latencies_ms: deque[float] = deque(maxlen=1024)
        self._requests_checked = 0

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        """Score and rank candidate documents against ``query`` using BM25 + TF-IDF cosine."""
        t0 = time.perf_counter()
        self._requests_checked += 1

        if not documents:
            self._latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return []

        query_tokens = _tokenize(query)
        doc_tokens_list = [_tokenize(doc) for doc in documents]
        num_docs = len(documents)
        avg_dl = max(1.0, sum(len(toks) for toks in doc_tokens_list) / num_docs)

        df: Counter[str] = Counter()
        for toks in doc_tokens_list:
            for term in set(toks):
                df[term] += 1

        def idf(term: str) -> float:
            freq = df.get(term, 0)
            return math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))

        q_counts = Counter(query_tokens)
        q_tfidf = {term: (1.0 + math.log(cnt)) * idf(term) for term, cnt in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_tfidf.values())) or 1.0

        raw_bm25: list[float] = []
        raw_cos: list[float] = []

        for toks in doc_tokens_list:
            d_counts = Counter(toks)
            dl = max(1, len(toks))

            bm25 = 0.0
            for term in q_counts:
                tf = d_counts.get(term, 0)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                    bm25 += idf(term) * ((tf * (self.k1 + 1.0)) / denom)
            raw_bm25.append(bm25)

            d_tfidf = {term: (1.0 + math.log(cnt)) * idf(term) for term, cnt in d_counts.items()}
            d_norm = math.sqrt(sum(v * v for v in d_tfidf.values())) or 1.0
            dot = sum(q_tfidf[t] * d_tfidf.get(t, 0.0) for t in q_tfidf)
            raw_cos.append(dot / (q_norm * d_norm))

        max_bm25 = max(raw_bm25) if raw_bm25 else 0.0
        results: list[RerankResult] = []
        for idx, doc in enumerate(documents):
            norm_bm25 = (raw_bm25[idx] / max_bm25) if max_bm25 > 0.0 else 0.0
            cos = raw_cos[idx]
            combined = self.bm25_weight * norm_bm25 + (1.0 - self.bm25_weight) * cos
            results.append(
                RerankResult(
                    index=idx,
                    document=doc,
                    score=round(combined, 6),
                    bm25_score=round(raw_bm25[idx], 6),
                    cosine_score=round(cos, 6),
                )
            )

        results.sort(key=lambda item: (-item.score, item.index))
        self._latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return results[:top_k] if top_k is not None else results

    def metric_snapshot(self) -> CPUPluginMetric:
        """Return real measured latencies (None when unchecked — Rule 0)."""
        return CPUPluginMetric(
            name="cpu_reranker",
            enabled=self.enabled,
            p50_ms=_percentile(self._latencies_ms, 50.0),
            p95_ms=_percentile(self._latencies_ms, 95.0),
            requests_checked=self._requests_checked,
            requests_blocked=0,
        )
