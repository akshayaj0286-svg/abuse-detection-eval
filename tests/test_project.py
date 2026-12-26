import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from abuse_eval import api, llm_compare
from abuse_eval.attacks import ATTACKS, attack
from abuse_eval.data import assign_split, clean, dedup_key
from abuse_eval.model import build, normalise, threshold_for_precision
from abuse_eval.monitor import psi


def test_clean_removes_identifiers():
    assert clean("RT @someone: look &amp; see http://x.co/a") == "USER : look & see URL"


def test_retweets_share_a_split():
    a, b = dedup_key("RT @a: Hello there!"), dedup_key("hello there")
    assert a == b and assign_split(a) == assign_split(b)


@pytest.mark.parametrize("name", ATTACKS)
def test_attacks_are_repeatable_and_change_text(name):
    text = "several ordinary words appear inside this sentence USER"
    out = attack(text, name, rate=1.0)
    assert out == attack(text, name, rate=1.0) != text
    assert out.endswith("USER")


def test_normalise_undoes_obfuscation_but_keeps_numbers():
    assert normalise("t3rr1bl3 ter.rible terrrrible") == "terrible terrible terible"
    assert normalise("call 30 people in 2013") == "call 30 people in 2013"


def test_threshold_meets_target_precision():
    y, s = np.array([0, 0, 1, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    cut = threshold_for_precision(y, s, 1.0)
    assert cut == 0.8 and y[s >= cut].mean() == 1.0


def test_psi_is_low_for_same_data_and_high_for_shifted():
    rng = np.random.default_rng(0)
    ref = np.histogram(rng.beta(2, 8, 5000), bins=np.linspace(0, 1, 11))[0].tolist()
    assert psi(ref, rng.beta(2, 8, 5000)) < 0.05
    assert psi(ref, rng.beta(8, 2, 5000)) > 0.2


@pytest.fixture
def bundle():
    texts = ["bad nasty awful thing"] * 10 + ["nice kind lovely thing"] * 10
    model = build("hardened").fit(texts, [1] * 10 + [0] * 10)
    return {"model": model, "threshold": 0.5, "reference_hist": [1] * 10}


def test_api(bundle, tmp_path, monkeypatch):
    path = tmp_path / "m.joblib"
    joblib.dump(bundle, path)
    monkeypatch.setattr(api, "ARTIFACT", path)
    api.bundle.cache_clear()
    client = TestClient(api.app)
    assert client.post("/score", json={"text": "nasty awful"}).json()["send_to_human_review"]
    assert not client.post("/score", json={"text": "lovely kind"}).json()["send_to_human_review"]
    assert client.post("/score", json={"text": ""}).status_code == 422
    assert client.get("/drift").json()["status"] == "not enough traffic"
    api.bundle.cache_clear()


def test_llm_parse_and_base_rate_weighting(bundle):
    assert [llm_compare.parse(r) for r in ("YES", "no.", "", "Maybe")] == [1, 0, None, None]
    label = pd.Series([1] * 10 + [0] * 10)
    flagged = pd.Series([1.0] * 8 + [0.0] * 2 + [1.0] * 2 + [0.0] * 8)
    m = llm_compare.summarise(label, flagged, base_rate=0.05)
    assert m["recall"] == 0.8
    assert m["precision_at_base_rate"] == pytest.approx(0.04 / (0.04 + 0.19), abs=1e-3)

    posts = pd.DataFrame({"text": ["awful nasty"] * 5 + ["kind {x}"] * 15,
                          "label": [1] * 5 + [0] * 15})
    out = llm_compare.compare(posts, 5, lambda p: "YES" if "awful" in p else "", bundle)
    assert out["llm_policy"]["recall"] == 1.0 and out["llm_policy"]["unanswered"] == 5
