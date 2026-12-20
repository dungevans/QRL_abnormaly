"""Documented English dialogue metrics; scores are not clinical correctness."""
from __future__ import annotations

from collections import Counter
import math
import warnings

import nltk
from nltk.corpus import wordnet
from nltk.tokenize import TreebankWordTokenizer
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from nltk.translate.nist_score import corpus_nist


def check_metric_resources() -> None:
    try:
        wordnet.ensure_loaded()
    except LookupError as exc:
        raise RuntimeError(
            "METEOR requires NLTK WordNet. Before training, run: "
            "python -m nltk.downloader wordnet omw-1.4 "
            "(or set NLTK_DATA to an existing offline resource directory)."
        ) from exc


def metric_signature() -> dict:
    return {
        "implementation": f"nltk-{nltk.__version__}",
        "tokenization": "TreebankWordTokenizer, lowercase",
        "bleu": "corpus BLEU, uniform cumulative 2/4-gram weights, no smoothing, 0-100",
        "meteor": "mean sentence METEOR, NLTK English Porter/WordNet defaults, 0-100",
        "nist4": "corpus NIST-4; 0 for corpora with no usable 4-grams/matches",
        "distinct": "corpus unique n-grams / corpus total n-grams, 0-100",
        "entropy4": "corpus 4-gram entropy, natural logarithm (nats)",
        "references": "one full untruncated text reference per example",
    }


def dialogue_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    if len(predictions) != len(references) or not predictions:
        raise ValueError("Metrics require equally sized, non-empty prediction/reference lists.")
    tokenizer = TreebankWordTokenizer()
    hypotheses = [tokenizer.tokenize(text.lower()) for text in predictions]
    targets = [[tokenizer.tokenize(text.lower())] for text in references]
    if any(not reference[0] for reference in targets):
        raise ValueError("A benchmark reference cannot be empty.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bleu2 = corpus_bleu(targets, hypotheses, weights=(.5, .5))
        bleu4 = corpus_bleu(targets, hypotheses, weights=(.25,) * 4)
    try:
        nist4 = corpus_nist(targets, hypotheses, n=4)
    except (ZeroDivisionError, ValueError):
        # NLTK cannot normalize NIST on short or completely empty outputs.
        nist4 = 0.0
    meteor = sum(meteor_score(reference, hypothesis) if hypothesis else 0.0
                 for reference, hypothesis in zip(targets, hypotheses)) / len(hypotheses)
    counts = {
        order: Counter(tuple(words[i:i + order]) for words in hypotheses
                       for i in range(max(len(words) - order + 1, 0)))
        for order in (1, 2, 4)
    }
    total4 = sum(counts[4].values())
    entropy4 = -sum((count / total4) * math.log(count / total4)
                    for count in counts[4].values()) if total4 else 0.0
    return {
        "bleu2": 100.0 * bleu2,
        "bleu4": 100.0 * bleu4,
        "nist4": float(nist4),
        "meteor": 100.0 * meteor,
        "distinct1": 100.0 * len(counts[1]) / max(sum(counts[1].values()), 1),
        "distinct2": 100.0 * len(counts[2]) / max(sum(counts[2].values()), 1),
        "entropy4": entropy4,
        "avg_length": sum(map(len, hypotheses)) / len(hypotheses),
        "empty_response_rate": sum(not words for words in hypotheses) / len(hypotheses),
        "generation_example_count": len(hypotheses),
    }
