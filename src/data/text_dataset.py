"""Text misinformation dataset built on sklearn's 20 Newsgroups corpus.

Uses `sklearn.datasets.fetch_20newsgroups` (zero owner permission required).
Controlled linguistic perturbations are applied strictly AFTER document-level
train/val/test splitting to prevent data leakage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import joblib
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset

from src.config import TextConfig

SENSATIONAL_PREFIXES: tuple[str, ...] = (
    "BREAKING: ",
    "URGENT LEAK!! ",
    "EXPOSED: What they do NOT want you to know — ",
    "SHOCKING UPDATE: ",
    "SHARE BEFORE DELETED: ",
)

SENSATIONAL_SUFFIXES: tuple[str, ...] = (
    " Share immediately before authorities censor this!",
    " 100% GUARANTEED secret insiders are hiding!",
    " Everyone is waking up to this unbelievable truth!!",
    " Mainstream sources REFUSE to report this!",
)

URGENCY_LEXICON: frozenset[str] = frozenset(
    {
        "breaking", "urgent", "exposed", "shocking", "secret", "guaranteed",
        "miracle", "censor", "deleted", "hoax", "conspiracy", "banned",
        "coverup", "refuse", "unbelievable", "immediately", "wake", "leak",
    }
)

HEDGING_LEXICON: frozenset[str] = frozenset(
    {
        "according", "study", "reported", "evidence", "suggests", "however",
        "research", "university", "published", "analysis", "estimate", "source",
        "data", "review", "journal", "official", "verified", "observed",
    }
)

CREDIBLE_TEMPLATES: tuple[str, ...] = (
    "According to the published report, ",
    "Researchers noted in their analysis that ",
    "Official records indicate that ",
)


def extract_linguistic_cues(text: str) -> np.ndarray:
    """Compute 8 interpretable linguistic features linked to misinformation."""
    cleaned = text.strip()
    if not cleaned:
        return np.zeros(8, dtype=np.float32)

    alpha_chars = [c for c in cleaned if c.isalpha()]
    upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / max(len(alpha_chars), 1)
    words = re.findall(r"[A-Za-z']+", cleaned.lower())
    n_words = max(len(words), 1)

    excl_density = min(cleaned.count("!") / max(len(cleaned) / 40.0, 1.0), 1.0)
    quest_density = min(cleaned.count("?") / max(len(cleaned) / 60.0, 1.0), 1.0)
    urgency_rate = min(sum(1 for w in words if w in URGENCY_LEXICON) / max(n_words * 0.15, 1.0), 1.0)
    hedge_rate = min(sum(1 for w in words if w in HEDGING_LEXICON) / max(n_words * 0.10, 1.0), 1.0)
    digit_ratio = min(sum(1 for c in cleaned if c.isdigit()) / max(len(cleaned) * 0.15, 1.0), 1.0)
    avg_word_len = min(sum(len(w) for w in words) / n_words / 10.0, 1.0)
    burst_flag = 1.0 if re.search(r"[!?]{2,}", cleaned) else 0.0

    return np.array(
        [upper_ratio, excl_density, quest_density, urgency_rate, hedge_rate, digit_ratio, avg_word_len, burst_flag],
        dtype=np.float32,
    )


def _normalize_article(raw_text: str, max_chars: int = 420) -> str:
    return " ".join(raw_text.split())[:max_chars].strip()


def _apply_misinformation_perturbation(text: str, rng: np.random.Generator) -> str:
    prefix = SENSATIONAL_PREFIXES[int(rng.integers(0, len(SENSATIONAL_PREFIXES)))]
    suffix = SENSATIONAL_SUFFIXES[int(rng.integers(0, len(SENSATIONAL_SUFFIXES)))]
    stripped = re.sub(
        r"\b(according to|reported by|evidence suggests|researchers found)\b",
        "rumors claim",
        text,
        flags=re.IGNORECASE,
    )
    tokens = stripped.split()
    long_indices = [i for i, tok in enumerate(tokens) if len(tok) >= 6 and tok.isalpha()]
    if long_indices:
        pick = int(rng.choice(long_indices))
        tokens[pick] = tokens[pick].upper()
    return f"{prefix}{' '.join(tokens)}{suffix}"


def _apply_credible_framing(text: str, rng: np.random.Generator) -> str:
    if rng.random() < 0.45:
        lead = CREDIBLE_TEMPLATES[int(rng.integers(0, len(CREDIBLE_TEMPLATES)))]
        return f"{lead}{text[0].lower() + text[1:] if len(text) > 1 else text}"
    return text


@dataclass
class TextPipeline:
    """Serializable TF-IDF + SVD + StandardScaler feature extractor."""

    vectorizer: TfidfVectorizer
    svd: TruncatedSVD
    scaler: StandardScaler

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        tfidf = self.vectorizer.transform(texts)
        semantic = self.svd.transform(tfidf).astype(np.float32)
        cues = np.vstack([extract_linguistic_cues(t) for t in texts])
        combined = np.hstack([semantic, cues])
        return self.scaler.transform(combined).astype(np.float32)

    def save(self, path: str) -> None:
        joblib.dump({"vectorizer": self.vectorizer, "svd": self.svd, "scaler": self.scaler}, path)

    @classmethod
    def load(cls, path: str) -> "TextPipeline":
        bundle = joblib.load(path)
        return cls(vectorizer=bundle["vectorizer"], svd=bundle["svd"], scaler=bundle["scaler"])


class TextFeatureDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def build_text_splits(
    cfg: TextConfig,
    seed: int = 42,
) -> tuple[TextFeatureDataset, TextFeatureDataset, TextFeatureDataset, TextPipeline]:
    rng = np.random.default_rng(seed)
    corpus = fetch_20newsgroups(
        subset="all",
        categories=list(cfg.categories),
        remove=("headers", "footers", "quotes"),
    )
    excerpts = [_normalize_article(doc) for doc in corpus.data]
    excerpts = [doc for doc in excerpts if len(doc) >= 80]
    rng.shuffle(excerpts)
    excerpts = excerpts[: cfg.max_samples_per_class * len(cfg.categories)]

    train_docs, temp_docs = train_test_split(excerpts, test_size=0.30, random_state=seed)
    val_docs, test_docs = train_test_split(temp_docs, test_size=0.50, random_state=seed)

    def make_binary_pairs(docs: Sequence[str], split_rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
        texts: list[str] = []
        labels: list[float] = []
        for doc in docs:
            texts.append(_apply_credible_framing(doc, split_rng))
            labels.append(0.0)
            texts.append(_apply_misinformation_perturbation(doc, split_rng))
            labels.append(1.0)
        return texts, np.array(labels, dtype=np.float32)

    x_train_raw, y_train = make_binary_pairs(train_docs, np.random.default_rng(seed + 1))
    x_val_raw, y_val = make_binary_pairs(val_docs, np.random.default_rng(seed + 2))
    x_test_raw, y_test = make_binary_pairs(test_docs, np.random.default_rng(seed + 3))

    vectorizer = TfidfVectorizer(max_features=cfg.tfidf_max_features, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    tfidf_train = vectorizer.fit_transform(x_train_raw)
    svd = TruncatedSVD(n_components=cfg.svd_components, random_state=seed)
    sem_train = svd.fit_transform(tfidf_train).astype(np.float32)
    cue_train = np.vstack([extract_linguistic_cues(t) for t in x_train_raw])
    scaler = StandardScaler()
    x_train = scaler.fit_transform(np.hstack([sem_train, cue_train])).astype(np.float32)

    pipeline = TextPipeline(vectorizer=vectorizer, svd=svd, scaler=scaler)
    x_val = pipeline.transform(x_val_raw)
    x_test = pipeline.transform(x_test_raw)

    return (
        TextFeatureDataset(x_train, y_train),
        TextFeatureDataset(x_val, y_val),
        TextFeatureDataset(x_test, y_test),
        pipeline,
    )