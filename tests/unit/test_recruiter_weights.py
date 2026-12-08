"""Unit tests for recruiter per-JD weight normalization and score reweighting."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import ats_service as svc
from scripts.ats_service import normalize_weights, reweight, v31_config
from src.parser.match_schemas import ATS_WEIGHTS
from src.scoring.runtime_v3 import score_pair_v3
from tests.unit.test_ats_scorer import inputs

AS_OF = date(2024, 1, 1)


def _base_weights(**overrides) -> dict:
    w = {"skills": 30, "title": 20, "experience": 15, "education": 10, "industry": 10, "location": 8, "salary": 7}
    w.update(overrides)
    return w


def test_normalize_weights_valid_cases():
    default = normalize_weights(_base_weights())
    assert list(default.keys()) == list(ATS_WEIGHTS.keys())
    assert sum(default.values()) == pytest.approx(1.0)
    assert default == pytest.approx(ATS_WEIGHTS)

    skills_only = normalize_weights({k: (100 if k == "skills" else 0) for k in ATS_WEIGHTS})
    assert skills_only == {k: (1.0 if k == "skills" else 0.0) for k in ATS_WEIGHTS}

    unscaled = normalize_weights({"skills": 2, "title": 2, "experience": 0, "education": 0, "industry": 0, "location": 0, "salary": 0})
    assert unscaled["skills"] == pytest.approx(0.5)
    assert unscaled["title"] == pytest.approx(0.5)
    assert sum(unscaled.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad",
    [
        {k: 10 for k in ATS_WEIGHTS if k != "salary"},  # missing key
        _base_weights(extra=5),  # extra key
        _base_weights(skills=-1),  # negative
        _base_weights(skills=101),  # > 100
        _base_weights(skills=True),  # bool
        _base_weights(skills=False),  # bool
        _base_weights(skills="30"),  # string
        _base_weights(skills=float("nan")),  # nan
        _base_weights(skills=float("inf")),  # inf
        _base_weights(skills=10**400),  # int too big for a float: 400, not a 500
        {k: 0 for k in ATS_WEIGHTS},  # all zero
        "not a dict",  # wrong container
    ],
)
def test_normalize_weights_rejects_invalid_inputs(bad):
    with pytest.raises(ValueError):
        normalize_weights(bad)


def test_reweight_updates_overall_score_and_preserves_default():
    cv, jd = inputs()
    jd.document.title = "Accountant"  # lower title/experience/industry so skills differs from overall_score
    result = score_pair_v3(cv, jd, config=v31_config(), as_of_date=AS_OF)
    assert result.scores.skills != result.overall_score

    skills_only = {k: (1.0 if k == "skills" else 0.0) for k in ATS_WEIGHTS}
    reweighted = reweight(result, skills_only)
    assert reweighted.overall_score == result.scores.skills
    assert reweighted.unrounded_overall_score == pytest.approx(result.unrounded_scores.skills)
    assert reweighted.scores == result.scores

    same = reweight(result, ATS_WEIGHTS)
    assert same.overall_score == result.overall_score
    assert same.unrounded_overall_score == pytest.approx(result.unrounded_overall_score)


def test_service_match_applies_custom_weights_and_reports_weights(tmp_path, monkeypatch):
    import src.embeddings.qwen as qwen_mod

    cv, jd = inputs()
    jd.document.title = "Accountant"

    class FakeEmbedder:
        def encode(self, texts, query=False):
            vecs = []
            for i, t in enumerate(texts, 1):
                v = np.array([float(len(t) % 7 + 1), float(i + (2 if query else 1))], dtype=np.float32)
                vecs.append(v / np.linalg.norm(v))
            return np.vstack(vecs)

    monkeypatch.setattr(svc, "JD_EMB", tmp_path / "jd_emb.npz")
    monkeypatch.setattr(qwen_mod, "QwenEmbedder", FakeEmbedder)
    ranker = svc.Ranker({"jd_001": "Backend engineer with Python, Django, and PostgreSQL experience."})

    class Cache:
        def get(self, text, kind):
            return cv if kind == "resume" else jd

    monkeypatch.setattr(svc, "V4Client", lambda llm=None: None)
    monkeypatch.setattr(svc, "_llm", lambda: SimpleNamespace())
    monkeypatch.setattr(svc, "_cache", lambda *a, **k: Cache())
    monkeypatch.setattr(svc, "o5_explain", lambda facts, vi, llm: ("Checked summary.", "o5"))

    pasted_jd = "Accountant role needing Python, SQL, and Docker experience. " * 4
    default_out = svc.match("Candidate CV with Python and SQL", "2024-01-01", ranker=ranker, jd_text=pasted_jd)
    assert default_out["weights"] == ATS_WEIGHTS

    skills_only = {k: (1.0 if k == "skills" else 0.0) for k in ATS_WEIGHTS}
    custom_out = svc.match("Candidate CV with Python and SQL", "2024-01-01", ranker=ranker, jd_text=pasted_jd, weights=skills_only)
    assert custom_out["weights"] == skills_only
    assert custom_out["matches"][0]["rule_score"] == custom_out["matches"][0]["scores"]["skills"]
    assert custom_out["matches"][0]["rule_score"] != default_out["matches"][0]["rule_score"]
    assert custom_out["matches"][0]["fit"] == default_out["matches"][0]["fit"]
    assert custom_out["matches"][0]["grade"] == default_out["matches"][0]["grade"]
    assert f"rule score {custom_out['matches'][0]['rule_score']:.1f}/100" in custom_out["matches"][0]["explanation"][0]
