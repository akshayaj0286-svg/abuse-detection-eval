"""Download the Davidson et al. (2017) dataset, load it into SQLite and split it."""
import hashlib
import html
import re
import sqlite3
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "labeled_data.csv"
DB = ROOT / "data" / "abuse.db"
URL = (
    "https://raw.githubusercontent.com/t-davidson/"
    "hate-speech-and-offensive-language/master/data/labeled_data.csv"
)


def clean(text: str) -> str:
    """Remove markup and identifiers that should not drive a decision."""
    text = html.unescape(text)
    text = re.sub(r"https?://\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"\bRT\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def dedup_key(text: str) -> str:
    """Key that maps retweets and trivial variants of a post to one value."""
    text = re.sub(r"\b(user|url)\b", " ", clean(text).lower())
    return re.sub(r"[^a-z0-9]+", "", text)


def assign_split(key: str) -> str:
    """Deterministic 60/20/20 split, stable when rows are added or reordered."""
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 60 else "val" if bucket < 80 else "test"


def build_db() -> None:
    RAW.parent.mkdir(exist_ok=True)
    if not RAW.exists():
        urllib.request.urlretrieve(URL, RAW)
    df = pd.read_csv(RAW, index_col=0)
    posts = pd.DataFrame(
        {
            "post_id": df.index,
            "raw_text": df["tweet"],
            "text": df["tweet"].map(clean),
            "dedup_key": df["tweet"].map(dedup_key),
            "n_annotators": df["count"],
            "votes_hate": df["hate_speech"],
            "votes_offensive": df["offensive_language"],
            "votes_neither": df["neither"],
            "label": (df["class"] == 0).astype(int),
            "original_class": df["class"].map({0: "hate", 1: "offensive", 2: "neither"}),
        }
    )
    posts["split"] = posts["dedup_key"].map(assign_split)
    with sqlite3.connect(DB) as con:
        posts.to_sql("posts", con, if_exists="replace", index=False)
        con.executescript((ROOT / "sql" / "01_build_features.sql").read_text())


def load(split: str) -> pd.DataFrame:
    with sqlite3.connect(DB) as con:
        return pd.read_sql(
            "SELECT * FROM model_posts WHERE split = ? ORDER BY post_id", con, params=(split,)
        )


if __name__ == "__main__":
    build_db()
    with sqlite3.connect(DB) as con:
        print(pd.read_sql((ROOT / "sql" / "02_data_audit.sql").read_text(), con).to_string(index=False))
