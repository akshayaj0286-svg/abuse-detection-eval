"""Candidate models and decision-threshold selection."""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import FeatureUnion, Pipeline

UNLEET = str.maketrans({"@": "a", "3": "e", "1": "i", "0": "o", "$": "s"})


def normalise(text: str) -> str:
    """Undo common obfuscation: leetspeak, punctuation inside words, long repeats."""
    text = text.lower()
    text = re.sub(
        r"\S*[a-z]\S*",
        lambda m: re.sub(r"[@310$](?=[a-z@310$])|(?<=[a-z])[@310$]",
                         lambda c: c.group().translate(UNLEET), m.group()),
        text,
    )
    text = re.sub(r"(?<=[a-z])[.*_\-](?=[a-z])", "", text)
    return re.sub(r"([a-z])\1{2,}", r"\1", text)


def _words(**kw):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, **kw)


def _chars(**kw):
    return TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True, **kw
    )


def _classifier(C: float):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=1000)


def build(name: str, C: float = 1.0) -> Pipeline:
    if name == "baseline":
        features = _words()
    elif name == "hardened":
        features = FeatureUnion(
            [("words", _words(preprocessor=normalise)), ("chars", _chars(preprocessor=normalise))]
        )
    else:
        raise ValueError(name)
    return Pipeline([("features", features), ("clf", _classifier(C))])


def threshold_for_precision(y, scores, target: float) -> float:
    """Lowest threshold that reaches the target precision, i.e. the one with most recall."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    ok = np.flatnonzero((precision[:-1] >= target) & (recall[:-1] > 0))
    if len(ok) == 0:
        raise ValueError(f"No threshold reaches precision {target}")
    return float(thresholds[ok[0]])
