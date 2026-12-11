"""Web service contract, with the models stubbed out (no Ollama, no bge-m3). Every test runs on the SQLite history and,
when PG_TEST_DSN points at a PostgreSQL server (as in CI), again on a fresh PostgreSQL history database."""
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from scripts import ats_service as svc

CV = "Software engineer with five years of Python, Django and PostgreSQL experience building web services. " * 4


@pytest.fixture(params=["sqlite", "postgres"])
def history(request, monkeypatch, tmp_path):
    monkeypatch.delenv("HISTORY_DSN", raising=False)
    monkeypatch.setenv("HISTORY_DB", str(tmp_path / "history.sqlite"))
    if request.param == "sqlite":
        yield
        return
    base = os.environ.get("PG_TEST_DSN") or pytest.skip("PG_TEST_DSN not set: PostgreSQL history not tested")
    import psycopg
    from psycopg.conninfo import make_conninfo
    name = f"history_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(base, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    monkeypatch.setenv("HISTORY_DSN", make_conninfo(base, dbname=name))
    yield
    with psycopg.connect(base, autocommit=True) as admin:
        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def client(monkeypatch, tmp_path, history):
    calls = []
    (tmp_path / "jd_001.txt").write_text("Backend Developer. Python, Django, PostgreSQL.", encoding="utf-8")
    monkeypatch.setattr(svc, "ROOT", tmp_path)
    monkeypatch.setattr(svc, "corpus_ranker", lambda: "RANKER")
    monkeypatch.setattr(svc, "_retrieval_index", lambda: None)  # start-up loads: the real index is git-ignored data
    monkeypatch.setattr(svc, "_llm", lambda: None)
    monkeypatch.setattr(svc, "_jd_paths", lambda: {"jd_001": "jd_001.txt", "jd_002": "jd_002.txt"})
    monkeypatch.setattr(svc, "corpus_ids", lambda: ["jd_001", "jd_002"])
    (tmp_path / "jd_002.txt").write_text("job_title:\nAccountant\n\nNeeds Python for reports.", encoding="utf-8")

    def fake_match(text, as_of, top, pool, ranker, on_step=None, on_token=None, jd_text=None, weights=None,
                   include_closed=True):
        entry = (text, as_of, top, ranker) if jd_text is None else (text, as_of, top, ranker, jd_text)
        calls.append(entry if weights is None else (*entry, weights))
        if not include_closed:
            calls.append("open jobs only")
        for t in '{"skills": [' * 4 if on_token else ():
            on_token(t)
        nodes = ("extract", "score", "rank") if jd_text is not None else ("extract", "retrieve", "score", "rank")
        for node in nodes if on_step else ():
            on_step(node)
        if jd_text is not None:
            return {"as_of": as_of, "retrieved": False, "pool": 1, "skipped": {}, "ranking_model": "hybrid_qwen_v1",
                    "matches": [{"jd": "pasted", "title": "Pasted Backend Role", "fit": 88.5, "grade": "Good Fit",
                                 "job_text": jd_text}]}
        return {"as_of": as_of, "retrieved": True, "pool": 20, "skipped": {}, "ranking_model": "hybrid_qwen_v1",
                "matches": [{"jd": "jd_001", "title": "Backend Developer", "fit": 81.0, "grade": "Good Fit"}]}
    monkeypatch.setattr(svc, "match", fake_match)
    from src.api.app import app
    with TestClient(app) as c:
        c.calls = calls
        yield c


def test_pasted_text_is_matched_with_the_corpus_ranker(client):
    r = client.post("/api/match", data={"text": CV, "top": "3", "as_of": "2026-11-04"})
    assert r.status_code == 200 and r.json()["matches"][0]["jd"] == "jd_001" and "job_text" in r.json()["matches"][0]
    assert client.calls == [(CV, "2026-11-04", 3, "RANKER")]


def test_bad_inputs_are_refused_with_a_reason(client):
    assert client.post("/api/match", data={"text": "too short"}).status_code == 400
    assert client.post("/api/match", files={"file": ("cv.exe", b"MZ", "application/octet-stream")}).status_code == 415
    assert client.post("/api/match", files={"file": ("cv.txt", b"x" * (5 * 1024 * 1024 + 1), "text/plain")}).status_code == 413
    assert client.post("/api/match", files={"file": ("cv.txt", b"too short", "text/plain")}).status_code == 422
    assert client.post("/api/match", data={"text": CV, "top": "99"}).status_code == 400
    assert client.post("/api/match", data={"text": CV, "as_of": "tomorrow"}).status_code == 400
    assert client.calls == []


def test_stream_sends_tokens_steps_then_the_saved_result(client):
    import json
    r = client.post("/api/match/stream", data={"text": CV, "top": "3"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = [(e.split("\n")[0].removeprefix("event: "), json.loads(e.split("\n")[1].removeprefix("data: ")))
              for e in r.text.strip().split("\n\n")]
    kinds = [k for k, _ in events]
    assert kinds[0] == "token" and kinds[-1] == "result"
    assert [d["step"] for k, d in events if k == "step"] == ["extract", "retrieve", "score", "rank"]
    result = events[-1][1]
    assert result["run_id"] and "job_text" in result["matches"][0]
    assert client.get(f"/api/history/{result['run_id']}").json()["matches"][0]["jd"] == "jd_001"


def test_stream_refuses_bad_input_before_starting(client):
    assert client.post("/api/match/stream", data={"text": "too short"}).status_code == 400 and client.calls == []


def test_history_and_feedback(client):
    run = client.post("/api/match", data={"text": CV}).json()["run_id"]
    assert client.post("/api/feedback", json={"run_id": run, "jd": "jd_001", "vote": -1}).status_code == 200
    assert client.post("/api/feedback", json={"run_id": run, "jd": "jd_001", "vote": 1, "grade": "Potential Fit",
                                              "comment": "close, but no SQL"}).status_code == 200  # replaces the first vote
    assert client.get(f"/api/history/{run}").json()["feedback"] == {
        "jd_001": {"vote": 1, "grade": "Potential Fit", "comment": "close, but no SQL"}}
    assert client.get("/api/history").json()[0] | {"created": None, "seconds": None} == {
        "run_id": run, "created": None, "seconds": None, "feedback": 1,
        "top": [{"jd": "jd_001", "title": "Backend Developer", "grade": "Good Fit", "fit": 81.0}]}
    assert client.post("/api/feedback", json={"run_id": run, "jd": "jd_999", "vote": 1}).status_code == 404
    assert client.post("/api/feedback", json={"run_id": run, "jd": "jd_001", "vote": 5}).status_code == 422
    assert client.get("/api/history/999").status_code == 404


def test_metrics_count_matches_by_route_template(client):
    run = client.post("/api/match", data={"text": CV}).json()["run_id"]
    client.get(f"/api/history/{run}")
    client.post("/api/match", data={"text": "too short"})
    text = client.get("/metrics").text
    assert 'api_response_seconds_count{route="/api/match",status="200"}' in text
    assert 'api_response_seconds_count{route="/api/match",status="400"}' in text
    assert 'route="/api/history/{run_id}"' in text and f"/api/history/{run}" not in text  # one series per route
    assert "match_seconds_count" in text and "host_cpu_percent" in text and "matches_waiting 0.0" in text


def test_txt_upload_and_index_page(client):
    r = client.post("/api/match", files={"file": ("cv.txt", CV.encode(), "text/plain")})
    assert r.status_code == 200 and client.calls[0][0] == CV
    assert "CV Match" in client.get("/").text


def test_remote_ollama_is_never_polled(client, monkeypatch):
    """With a serverless Ollama (OLLAMA_API_KEY set), health checks and metric scrapes must not wake a billed GPU worker."""
    import httpx

    from src.scoring.v4_client import ollama_headers
    monkeypatch.setenv("OLLAMA_API_KEY", "rpa_test")
    monkeypatch.setattr(svc, "corpus_ids", lambda: ["jd_001"])
    monkeypatch.setattr(httpx, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError(f"polled Ollama: {a}")))
    assert client.get("/api/health").json()["extractor"].startswith("remote")
    assert client.get("/metrics").status_code == 200
    assert ollama_headers() == {"Authorization": "Bearer rpa_test"}
    monkeypatch.delenv("OLLAMA_API_KEY")
    assert ollama_headers() == {}


def test_pasted_jd_validation_with_jobs_stream_and_history_reopen(client, monkeypatch):
    import json
    from fastapi import HTTPException
    from src.api import app as app_mod
    from src.parser.llm_extractor import ExtractionError

    jd = ("We are hiring a Backend Python Engineer to design APIs with FastAPI, PostgreSQL, and Docker. " * 3).strip()

    # Direct helper checks: inputs() validation (200..12000) and with_jobs() preservation / no KeyError
    assert app_mod.inputs(None, CV, 5, "2026-11-04", "   \r\n\t  ")[2] is None
    assert app_mod.inputs(None, CV, 5, "2026-11-04", f"  {jd}  ")[2] == jd
    assert len(app_mod.inputs(None, CV, 5, "2026-11-04", "x" * 12000)[2]) == 12000
    with pytest.raises(HTTPException) as short_exc:
        app_mod.inputs(None, CV, 5, "2026-11-04", "x" * 199)
    assert short_exc.value.status_code == 400
    with pytest.raises(HTTPException) as long_exc:
        app_mod.inputs(None, CV, 5, "2026-11-04", "x" * 12001)
    assert long_exc.value.status_code == 400

    preserved = app_mod.with_jobs({"matches": [
        {"jd": "pasted", "job_text": "custom pasted posting"},
        {"jd": "jd_001", "job_text": "already present"},
        {"jd": "pasted"},
    ]})
    assert preserved["matches"][0]["job_text"] == "custom pasted posting"
    assert preserved["matches"][1]["job_text"] == "already present"
    assert "job_text" not in preserved["matches"][2]

    # Route validation: too short / >12000 -> 400; blank -> corpus mode
    assert client.post("/api/match", data={"text": CV, "jd_text": "too short"}).status_code == 400
    assert client.post("/api/match/stream", data={"text": CV, "jd_text": "too short"}).status_code == 400
    assert client.post("/api/match", data={"text": CV, "jd_text": "x" * 12001}).status_code == 400
    assert client.calls == []

    blank = client.post("/api/match", data={"text": CV, "as_of": "2026-11-04", "jd_text": "   "})
    assert blank.status_code == 200 and blank.json()["matches"][0]["jd"] == "jd_001"

    # Streamed pasted-JD match -> skips retrieve, saves job_text, reopens from /api/history/{run_id}, accepts feedback
    r = client.post("/api/match/stream", data={"text": CV, "as_of": "2026-11-04", "jd_text": f"\r\n{jd}\r\n"})
    assert r.status_code == 200
    events = [(e.split("\n")[0].removeprefix("event: "), json.loads(e.split("\n")[1].removeprefix("data: ")))
              for e in r.text.strip().split("\n\n")]
    assert [d["step"] for k, d in events if k == "step"] == ["extract", "score", "rank"]
    result = events[-1][1]
    assert result["retrieved"] is False and result["matches"][0]["jd"] == "pasted"
    assert result["matches"][0]["job_text"] == jd

    run_id = result["run_id"]
    reopened = client.get(f"/api/history/{run_id}").json()
    assert reopened["matches"][0]["jd"] == "pasted" and reopened["matches"][0]["job_text"] == jd
    assert client.get("/api/history").json()[0]["top"][0]["jd"] == "pasted"
    assert client.post("/api/feedback", json={"run_id": run_id, "jd": "pasted", "vote": 1}).status_code == 200

    # Addendum B: pasted-JD ExtractionError -> 422 JD-specific message on /api/match and SSE error event on /api/match/stream
    def fail_jd_match(*args, **kwargs):
        err = ExtractionError("JD context budget exceeded")
        err.source = "jd"
        raise err

    monkeypatch.setattr(svc, "match", fail_jd_match)
    sync_err = client.post("/api/match", data={"text": CV, "jd_text": jd})
    assert sync_err.status_code == 422 and "job description could not be read reliably" in sync_err.json()["detail"].lower()

    sse_err = client.post("/api/match/stream", data={"text": CV, "jd_text": jd})
    assert sse_err.status_code == 200
    err_events = [(e.split("\n")[0].removeprefix("event: "), json.loads(e.split("\n")[1].removeprefix("data: ")))
                  for e in sse_err.text.strip().split("\n\n")]
    assert err_events[-1][0] == "error" and err_events[-1][1]["status"] == 422
    assert "job description could not be read reliably" in err_events[-1][1]["detail"].lower()

    # CV ExtractionError during a pasted-JD request still reports the CV message
    def fail_cv_match(*args, **kwargs):
        err = ExtractionError("CV unreadable")
        err.source = "cv"
        raise err

    monkeypatch.setattr(svc, "match", fail_cv_match)
    cv_err = client.post("/api/match", data={"text": CV, "jd_text": jd})
    assert cv_err.status_code == 422 and "cv could not be read reliably" in cv_err.json()["detail"].lower()


def test_saved_jds_crud_and_validation(client):
    jd_text = ("We are hiring a Backend Python Engineer to build APIs with FastAPI, PostgreSQL, and Docker. " * 3).strip()
    raw_weights = {"skills": 50, "title": 20, "experience": 15, "education": 5, "industry": 5, "location": 5, "salary": 0}
    expected_weights = {k: v / 100 for k, v in raw_weights.items()}

    r1 = client.post("/api/jds", json={
        "title": "Backend Engineer",
        "text": f"\r\n{jd_text}\r\n",
        "weights": raw_weights,
        "source_url": "https://careerviet.vn/vi/tim-viec-lam/backend.html",
    })
    assert r1.status_code == 200
    first_id = r1.json()["id"]

    other_jd_text = ("Platform Engineer designing Kubernetes clusters, Terraform modules, observability, and CI pipelines. " * 3).strip()
    r2 = client.post("/api/jds", json={
        "title": "Platform Engineer",
        "text": other_jd_text,
        "weights": {"skills": 100, "title": 0, "experience": 0, "education": 0, "industry": 0, "location": 0, "salary": 0},
    })
    assert r2.status_code == 200
    second_id = r2.json()["id"]

    listing = client.get("/api/jds")
    assert listing.status_code == 200
    items = listing.json()
    assert [row["id"] for row in items] == [second_id, first_id]
    assert all("text" not in row for row in items)
    assert items[1]["title"] == "Backend Engineer"
    assert items[1]["weights"] == pytest.approx(expected_weights)
    assert items[1]["source_url"] == "https://careerviet.vn/vi/tim-viec-lam/backend.html"
    assert items[0]["source_url"] is None

    fetched = client.get(f"/api/jds/{first_id}")
    assert fetched.status_code == 200
    assert fetched.json()["text"] == jd_text
    assert fetched.json()["weights"] == pytest.approx(expected_weights)
    assert client.get("/api/jds/999999").status_code == 404

    deleted = client.delete(f"/api/jds/{first_id}")
    assert deleted.status_code == 200 and deleted.json() == {"deleted": True}
    assert client.get(f"/api/jds/{first_id}").status_code == 404
    assert client.delete(f"/api/jds/{first_id}").status_code == 404

    # Bad weights -> 400 (missing key, negative, all zero, bool)
    missing_key = {k: v for k, v in raw_weights.items() if k != "salary"}
    negative = raw_weights | {"skills": -5}
    all_zero = {k: 0 for k in raw_weights}
    with_bool = raw_weights | {"skills": True}
    for bad in (missing_key, negative, all_zero, with_bool):
        assert client.post("/api/jds", json={"title": "Bad", "text": jd_text, "weights": bad}).status_code == 400

    # Short text -> 400
    assert client.post("/api/jds", json={"title": "Short", "text": "too short", "weights": raw_weights}).status_code == 400


def test_match_with_saved_jd_id_and_conflicts(client):
    import json
    jd_text = ("Senior Python Developer building FastAPI microservices, SQL pipelines, and cloud deployments. " * 3).strip()
    raw_weights = {"skills": 60, "title": 20, "experience": 20, "education": 0, "industry": 0, "location": 0, "salary": 0}
    expected_weights = {"skills": 0.6, "title": 0.2, "experience": 0.2, "education": 0.0, "industry": 0.0, "location": 0.0, "salary": 0.0}

    jd_id = client.post("/api/jds", json={"title": "Senior Python", "text": jd_text, "weights": raw_weights}).json()["id"]

    # Unknown jd_id -> 404
    assert client.post("/api/match", data={"text": CV, "jd_id": "999999"}).status_code == 404
    assert client.post("/api/match/stream", data={"text": CV, "jd_id": "999999"}).status_code == 404

    # jd_text + jd_id together -> 400
    both = client.post("/api/match", data={"text": CV, "jd_text": jd_text, "jd_id": str(jd_id)})
    assert both.status_code == 400 and both.json()["detail"] == "Send either jd_text or jd_id."
    both_stream = client.post("/api/match/stream", data={"text": CV, "jd_text": jd_text, "jd_id": str(jd_id)})
    assert both_stream.status_code == 400 and both_stream.json()["detail"] == "Send either jd_text or jd_id."
    assert client.calls == []

    # Match with jd_id passes saved text and normalized weights
    res = client.post("/api/match", data={"text": CV, "as_of": "2026-11-04", "jd_id": str(jd_id)})
    assert res.status_code == 200
    assert len(client.calls) == 1
    assert client.calls[0][:5] == (CV, "2026-11-04", 5, "RANKER", jd_text)
    assert client.calls[0][5] == pytest.approx(expected_weights)

    # Stream match with jd_id passes saved text and normalized weights
    stream_res = client.post("/api/match/stream", data={"text": CV, "as_of": "2026-11-04", "jd_id": str(jd_id)})
    assert stream_res.status_code == 200
    events = [(e.split("\n")[0].removeprefix("event: "), json.loads(e.split("\n")[1].removeprefix("data: ")))
              for e in stream_res.text.strip().split("\n\n")]
    assert events[-1][0] == "result"
    assert len(client.calls) == 2
    assert client.calls[1][:5] == (CV, "2026-11-04", 5, "RANKER", jd_text)
    assert client.calls[1][5] == pytest.approx(expected_weights)


def test_pasted_jd_collection_dedup_and_invisibility(client):
    from contextlib import closing
    from src.api import app as app_mod

    jd_a = (
        "Senior Backend Python Engineer\n"
        "Build reliable REST APIs with FastAPI, PostgreSQL, Redis, Docker, and automated testing in production. " * 3
    ).strip()
    jd_a_ws = "Senior Backend Python Engineer\r\n\n  " + jd_a.split("\n", 1)[1].replace(" ", "   ")
    jd_b = jd_a.replace("PostgreSQL", "MySQL", 1)

    assert client.post("/api/match", data={"text": CV, "jd_text": jd_a}).status_code == 200
    assert client.post("/api/match/stream", data={"text": CV, "jd_text": jd_a}).status_code == 200
    assert client.post("/api/match", data={"text": CV, "jd_text": jd_a_ws}).status_code == 200
    assert client.post("/api/match", data={"text": CV, "jd_text": jd_b}).status_code == 200

    with closing(app_mod.db()) as con:
        rows = con.execute(
            "SELECT id, origin, title, seen_count, same_as FROM jds ORDER BY id"
        ).fetchall()
    assert len(rows) == 2
    assert rows[0][1] == "pasted" and rows[0][2] == "Senior Backend Python Engineer" and rows[0][3] == 3 and rows[0][4] is None
    assert rows[1][1] == "pasted" and rows[1][3] == 1 and rows[1][4] is None

    pasted_id = rows[0][0]
    assert client.get("/api/jds").json() == []
    assert client.get(f"/api/jds/{pasted_id}").status_code == 404
    assert client.delete(f"/api/jds/{pasted_id}").status_code == 404
    assert client.post("/api/match", data={"text": CV, "jd_id": str(pasted_id)}).status_code == 404

    assert client.get("/api/jds/stats").json() == {
        "recruiter": 0,
        "pasted": 2,
        "pasted_seen_total": 4,
        "pasted_linked": 0,
    }


def test_pasted_and_recruiter_same_as_link_both_directions_and_delete(client):
    from contextlib import closing
    from src.api import app as app_mod

    weights = {"skills": 30, "title": 20, "experience": 15, "education": 10, "industry": 10, "location": 8, "salary": 7}
    jd_rec_first = (
        "Data Platform Engineer\n"
        "Own Spark, Airflow, dbt, BigQuery, and Python data pipelines across analytics and finance teams. " * 3
    ).strip()
    jd_paste_first = (
        "Frontend React Engineer\n"
        "Build accessible TypeScript, Next.js, Tailwind CSS, and GraphQL web applications for enterprise users. " * 3
    ).strip()

    # Direction 1: recruiter saves first, then user pastes same text
    rec1_id = client.post("/api/jds", json={"title": "Data Platform Engineer", "text": jd_rec_first, "weights": weights}).json()["id"]
    assert client.post("/api/match", data={"text": CV, "jd_text": jd_rec_first}).status_code == 200

    # Direction 2: user pastes first, then recruiter saves same text
    assert client.post("/api/match", data={"text": CV, "jd_text": jd_paste_first}).status_code == 200
    rec2_id = client.post("/api/jds", json={"title": "Frontend React Engineer", "text": jd_paste_first, "weights": weights}).json()["id"]

    # Matching via jd_id does not add a pasted row
    assert client.post("/api/match", data={"text": CV, "jd_id": str(rec1_id)}).status_code == 200

    with closing(app_mod.db()) as con:
        pasted = con.execute("SELECT title, same_as FROM jds WHERE origin = 'pasted' ORDER BY id").fetchall()
    assert pasted == [("Data Platform Engineer", rec1_id), ("Frontend React Engineer", rec2_id)]

    assert client.get("/api/jds/stats").json() == {
        "recruiter": 2,
        "pasted": 2,
        "pasted_seen_total": 2,
        "pasted_linked": 2,
    }

    # Deleting a recruiter row clears same_as on linked pasted rows
    assert client.delete(f"/api/jds/{rec1_id}").status_code == 200
    with closing(app_mod.db()) as con:
        pasted_after = con.execute("SELECT title, same_as FROM jds WHERE origin = 'pasted' ORDER BY id").fetchall()
    assert pasted_after == [("Data Platform Engineer", None), ("Frontend React Engineer", rec2_id)]
    assert client.get("/api/jds/stats").json() == {
        "recruiter": 1,
        "pasted": 2,
        "pasted_seen_total": 2,
        "pasted_linked": 1,
    }


def test_recruiter_duplicate_detection_409_and_force_save(client):
    weights = {"skills": 40, "title": 20, "experience": 15, "education": 10, "industry": 5, "location": 5, "salary": 5}
    long_jd = (
        "We are looking for a Senior Backend Engineer to design distributed services in Python and Go, "
        "maintain PostgreSQL schemas, optimize query plans, build resilient Kafka consumers, monitor "
        "production latencies with Prometheus and Grafana, mentor junior developers during code reviews, "
        "collaborate closely with product managers on roadmap planning, document architecture decisions, "
        "and ship reliable APIs with comprehensive automated integration tests across staging environments."
    )
    near_copy = long_jd.replace("Grafana", "Datadog", 1)
    reworded = (
        "Hiring an experienced server-side developer focused on cloud infrastructure, containerized Rust "
        "microservices, relational storage tuning, continuous delivery workflows, incident response, "
        "security hardening, cross-functional sprint planning, and high-throughput external API gateways "
        "serving global enterprise customers in Ho Chi Minh City."
    )

    first = client.post("/api/jds", json={"title": "Senior Backend Engineer", "text": long_jd, "weights": weights})
    assert first.status_code == 200
    first_id = first.json()["id"]

    # Exact copy -> 409 with similarity 1.0
    exact = client.post("/api/jds", json={"title": "Different Title Copy", "text": long_jd, "weights": weights})
    assert exact.status_code == 409
    exact_detail = exact.json()["detail"]
    assert exact_detail["message"] == "This looks like a job you already saved."
    assert exact_detail["matches"] == [{"id": first_id, "title": "Senior Backend Engineer", "similarity": 1.0}]

    # Near copy (one word changed in long text, same title) -> 409 with 3-decimal similarity >= 0.90
    near = client.post("/api/jds", json={"title": "Senior Backend Engineer", "text": near_copy, "weights": weights})
    assert near.status_code == 409
    near_matches = near.json()["detail"]["matches"]
    assert len(near_matches) == 1 and near_matches[0]["id"] == first_id and 0.90 <= near_matches[0]["similarity"] < 1.0

    # Near body with unrelated title -> allowed (title-token Jaccard < 0.60)
    diff_title = client.post("/api/jds", json={"title": "Finance Operations Manager", "text": near_copy, "weights": weights})
    assert diff_title.status_code == 200

    # Reworded body with same title -> allowed (trigram Jaccard < 0.90)
    reworded_res = client.post("/api/jds", json={"title": "Senior Backend Engineer", "text": reworded, "weights": weights})
    assert reworded_res.status_code == 200

    # force=True saves exact copy as a second recruiter row
    forced = client.post("/api/jds", json={"title": "Senior Backend Engineer", "text": long_jd, "weights": weights, "force": True})
    assert forced.status_code == 200 and forced.json()["id"] != first_id


def test_collect_pasted_db_failure_does_not_block_match(client, monkeypatch):
    from src.api import app as app_mod

    jd_text = ("Staff Site Reliability Engineer maintaining Linux clusters, Terraform, Prometheus, and incident response. " * 3).strip()
    orig_db = app_mod.db

    def flaky_db():
        import inspect
        if any(f.function == "collect_pasted" for f in inspect.stack()):
            raise RuntimeError("disk busy")
        return orig_db()

    monkeypatch.setattr(app_mod, "db", flaky_db)
    res = client.post("/api/match", data={"text": CV, "jd_text": jd_text})
    assert res.status_code == 200


def test_jd_dedup_text_key_and_jaccard_helpers():
    from src.api.jd_dedup import (
        find_duplicate_recruiter_jds,
        first_line_title,
        lexical_normalize,
        text_key,
        title_jaccard,
        trigram_jaccard,
    )

    # NFC + whitespace collapse; preserves case, punctuation, diacritics, numbers
    assert text_key("  Lập  trình\r\nC#\t3.5  ") == text_key("La\u0323\u0302p trình C# 3.5")
    assert text_key("Python C#") != text_key("python c#")
    assert text_key("C# developer") != text_key("C developer")
    assert text_key("3.5 years") != text_key("35 years")

    assert first_line_title("\n  \n  Senior Engineer \nDetails") == "Senior Engineer"
    assert len(first_line_title("x" * 250)) == 200

    assert lexical_normalize("Senior (C#) - Developer, VN!") == "senior c developer vn"
    assert title_jaccard("School Sales Supervisor", "School Sales Supervisor - Edtech") == pytest.approx(0.75)
    assert title_jaccard("School Sales Supervisor", "Center Sales Supervisor") == pytest.approx(0.5)
    assert trigram_jaccard("too short", "too short") == 0.0
    assert trigram_jaccard("one two three four", "one two three four") == 1.0

    # find_duplicate_recruiter_jds sorts best first and caps at 3
    body = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma"
    key = text_key(body)
    existing = [(i, "Role", body, key) for i in range(1, 6)]
    top3 = find_duplicate_recruiter_jds("Role", body, key, existing)
    assert [m["id"] for m in top3] == [1, 2, 3] and all(m["similarity"] == 1.0 for m in top3)


def test_same_as_moves_to_the_remaining_copy_after_delete(client):
    from contextlib import closing
    from src.api import app as app_mod

    weights = {"skills": 30, "title": 20, "experience": 15, "education": 10, "industry": 10, "location": 8, "salary": 7}
    jd = ("QA Automation Engineer\n" +"Write Playwright and pytest suites for payment APIs and web apps. " * 4).strip()
    first = client.post("/api/jds", json={"title": "QA Automation Engineer", "text": jd, "weights": weights}).json()["id"]
    assert client.post("/api/match", data={"text": CV, "jd_text": jd}).status_code == 200
    second = client.post("/api/jds", json={"title": "QA Automation Engineer", "text": jd, "weights": weights,
                                           "force": True}).json()["id"]
    assert client.delete(f"/api/jds/{first}").status_code == 200
    with closing(app_mod.db()) as con:
        assert con.execute("SELECT same_as FROM jds WHERE origin = 'pasted'").fetchone()[0] == second


def test_edit_saved_jd_title_weights_window_and_text(client):
    from contextlib import closing
    from src.api import app as app_mod

    weights = {"skills": 30, "title": 20, "experience": 15, "education": 10, "industry": 10, "location": 8, "salary": 7}
    jd = ("Mobile Developer\n" +"Ship Kotlin and Swift apps with CI, tests and crash monitoring for a fintech. " * 4).strip()
    jd_id = client.post("/api/jds", json={"title": "Mobile Developer", "text": jd, "weights": weights,
                                          "hiring_from": "2026-10-01", "hiring_until": "2026-12-31"}).json()["id"]
    assert client.get("/api/jds").json()[0]["hiring_until"] == "2026-12-31"
    r = client.put(f"/api/jds/{jd_id}", json={"title": "Senior Mobile Developer", "weights": dict(weights, skills=0)})
    assert r.status_code == 200
    got = client.get(f"/api/jds/{jd_id}").json()
    assert got["title"] == "Senior Mobile Developer" and got["text"] == jd and got["weights"]["skills"] == 0
    assert got["hiring_from"] is None and got["hiring_until"] is None  # PUT replaces the window

    # a text edit moves the pasted-copy link from the old text to the new one
    assert client.post("/api/match", data={"text": CV, "jd_text": jd}).status_code == 200
    new_jd = jd.replace("fintech", "bank")
    assert client.post("/api/match", data={"text": CV, "jd_text": new_jd}).status_code == 200
    assert client.put(f"/api/jds/{jd_id}", json={"title": "Mobile Developer", "weights": weights, "text": new_jd,
                                                 "hiring_until": "2027-01-15"}).status_code == 200
    got = client.get(f"/api/jds/{jd_id}").json()
    assert got["text"] == new_jd and got["hiring_until"] == "2027-01-15"
    with closing(app_mod.db()) as con:
        links = dict(con.execute("SELECT text, same_as FROM jds WHERE origin = 'pasted'").fetchall())
    assert links == {jd: None, new_jd: jd_id}

    assert client.put(f"/api/jds/{jd_id}", json={"title": "X", "weights": {"skills": 1}}).status_code == 400
    assert client.put(f"/api/jds/{jd_id}", json={"title": "X", "weights": weights, "text": "too short"}).status_code == 400
    assert client.put(f"/api/jds/{jd_id}", json={"title": "X", "weights": weights, "hiring_from": "2026-12-31",
                                                 "hiring_until": "2026-10-01"}).status_code == 400
    assert client.post("/api/jds", json={"title": "X", "text": jd, "weights": weights,
                                         "hiring_until": "not a date"}).status_code == 422
    assert client.put("/api/jds/99999", json={"title": "X", "weights": weights}).status_code == 404


def test_old_sqlite_history_gets_the_hiring_window_columns(monkeypatch, tmp_path):
    import sqlite3
    from src.api import app as app_mod

    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as con:  # the jds table as first released, without the hiring window
        con.execute(app_mod.JDS_DDL.format(id="INTEGER").replace(", hiring_from TEXT, hiring_until TEXT", ""))
    monkeypatch.delenv("HISTORY_DSN", raising=False)
    monkeypatch.setenv("HISTORY_DB", str(path))
    with app_mod.db() as con:
        assert {"hiring_from", "hiring_until"} <= {r[1] for r in con.execute("PRAGMA table_info(jds)")}


def test_listed_job_by_id(client):
    got = client.get("/api/jobs/jd_001").json()
    assert got == {"id": "jd_001", "title": "Backend Developer. Python, Django, PostgreSQL.",
                   "text": "Backend Developer. Python, Django, PostgreSQL."}
    assert client.get("/api/jobs/jd_999").status_code == 404
    assert client.get("/api/jobs/..%2F..%2Fsecret").status_code == 404  # only known IDs are read


def test_listed_job_title_drops_the_file_label(client):
    (svc.ROOT / "jd_001.txt").write_text("Title: Backend Developer\nPython, Django.", encoding="utf-8")
    assert client.get("/api/jobs/jd_001").json()["title"] == "Backend Developer"
    (svc.ROOT / "jd_001.txt").write_text("job_title:\nAccounting Specialist\n\ncompany_name:\nKK", encoding="utf-8")
    assert client.get("/api/jobs/jd_001").json()["title"] == "Accounting Specialist"  # CareerViet layout


def test_search_listed_jobs(client):
    def ids(q):
        return [j["id"] for j in client.get("/api/jobs", params={"q": q}).json()["jobs"]]
    assert ids("") == ["jd_001", "jd_002"]  # empty query: all, by ID
    assert ids("python") == ["jd_001", "jd_002"]  # text hits only, by ID
    assert ids("PYTHON django") == ["jd_001"]  # every word must appear, any case
    assert ids("python accountant") == ["jd_002"]
    assert ids("jd_002") == ["jd_002"]
    assert ids("nurse") == []
    got = client.get("/api/jobs", params={"q": "reports"}).json()
    assert got == {"total": 1, "jobs": [{"id": "jd_002", "title": "Accountant"}]}


def test_search_puts_title_hits_first(client):
    (svc.ROOT / "jd_001.txt").write_text("Title: Data Analyst\nWorks with the accountant team.", encoding="utf-8")
    assert [j["id"] for j in client.get("/api/jobs", params={"q": "accountant"}).json()["jobs"]] == ["jd_002", "jd_001"]
    assert client.get("/api/jobs", params={"limit": 1}).json()["total"] == 2


def test_match_can_leave_out_closed_jobs(client):
    assert client.post("/api/match", data={"text": CV}).status_code == 200
    assert "open jobs only" not in client.calls  # included by default: results as evaluated
    assert client.post("/api/match", data={"text": CV, "include_closed": "false"}).status_code == 200
    assert client.calls[-1] == "open jobs only"
