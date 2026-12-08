"""Offline unit tests for CareerViet JD link fetching and POST /api/jd/fetch."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.scraper import jd_link
from src.scraper.jd_link import JDLinkError, fetch_jd

JOB_URL = "https://careerviet.vn/vi/tim-viec-lam/senior-software-engineer.35C86FED.html"
LONG_JD = "Senior Engineer\n\n" + "Build APIs. " * 20  # over the 200-character minimum the endpoint enforces


def _make_html(*blocks: str, title: str = "CareerViet Job") -> str:
    scripts = "\n".join(f'<script type="application/ld+json">{b}</script>' for b in blocks)
    return f"<!doctype html><html><head><title>{title}</title>{scripts}</head><body><main>Job</main></body></html>"


def _sample_posting(**overrides) -> dict:
    posting = {
        "@context": "https://schema.org/",
        "@type": "JobPosting",
        "title": "Senior Backend Engineer (Python &amp; FastAPI)",
        "description": (
            "<p>Build reliable APIs &amp; data pipelines.</p>"
            "<ul><li>Design <strong>FastAPI</strong> services</li><li>Optimize PostgreSQL queries</li></ul>"
            "<p><br><br></p><p>Great benefits.</p>"
        ),
        "experienceRequirements": {
            "@type": "OccupationalExperienceRequirements",
            "monthsOfExperience": 36,
            "description": "3 - 5 Years",
        },
        "educationRequirements": {
            "@type": "EducationalOccupationalCredential",
            "credentialCategory": "bachelor degree",
            "alternateName": "University",
        },
        "baseSalary": {
            "@type": "MonetaryAmount",
            "currency": "VND",
            "value": {
                "@type": "QuantitativeValue",
                "minValue": 25000000,
                "maxValue": 40000000,
                "unitText": "MONTH",
            },
        },
        "industry": "IT - Software",
        "jobLocation": {
            "@type": "Place",
            "address": {
                "@type": "PostalAddress",
                "addressRegion": "Ho Chi Minh",
            },
        },
        "employmentType": "FULL_TIME",
        "validThrough": "2020-01-15",
    }
    posting.update(overrides)
    return posting


def _client_for(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_parses_job_posting_and_expired_flags():
    past_html = _make_html(json.dumps(_sample_posting(validThrough="2020-01-15")))
    with _client_for(lambda req: httpx.Response(200, text=past_html)) as client:
        res = fetch_jd(JOB_URL, client=client)

    assert res["title"] == "Senior Backend Engineer (Python & FastAPI)"
    assert res["source"] == "careerviet.vn"
    assert res["expired"] is True
    assert "Senior Backend Engineer (Python & FastAPI)" in res["text"]
    assert "Location: Ho Chi Minh | Industry: IT - Software | Type: FULL_TIME" in res["text"]
    assert "Experience: 3 - 5 Years" in res["text"]
    assert "Education: University" in res["text"]
    assert "Salary: 25,000,000 - 40,000,000 VND / month" in res["text"]
    assert "Build reliable APIs & data pipelines." in res["text"]
    assert "Design FastAPI services" in res["text"]
    assert "<strong>" not in res["text"]
    assert "\n\n\n" not in res["text"]

    no_expiry = _sample_posting()
    del no_expiry["validThrough"]
    no_expiry_html = _make_html(json.dumps(no_expiry))
    with _client_for(lambda req: httpx.Response(200, text=no_expiry_html)) as client:
        res_open = fetch_jd(JOB_URL, client=client)
    assert res_open["expired"] is False

    future_html = _make_html(json.dumps(_sample_posting(validThrough="2099-12-31T23:59:59Z")))
    with _client_for(lambda req: httpx.Response(200, text=future_html)) as client:
        res_future = fetch_jd(JOB_URL, client=client)
    assert res_future["expired"] is False

    bad_date_html = _make_html(json.dumps(_sample_posting(validThrough="not-a-date")))
    with _client_for(lambda req: httpx.Response(200, text=bad_date_html)) as client:
        res_bad = fetch_jd(JOB_URL, client=client)
    assert res_bad["expired"] is False


def test_skips_invalid_jsonld_handles_graph_and_omits_missing_lines():
    minimal_posting = {
        "@type": "JobPosting",
        "title": "Data Analyst",
        "description": "<p>Analyze business metrics.</p>",
        "educationRequirements": {"credentialCategory": "Bachelor"},
    }
    graph_block = json.dumps({"@context": "https://schema.org", "@graph": [{"@type": "WebPage"}, minimal_posting]})
    page = _make_html("{not valid json", json.dumps([{"@type": "BreadcrumbList"}]), graph_block)

    with _client_for(lambda req: httpx.Response(200, text=page)) as client:
        res = fetch_jd(JOB_URL, client=client)

    assert res["title"] == "Data Analyst"
    assert res["expired"] is False
    assert res["text"] == "Data Analyst\nEducation: Bachelor\n\nAnalyze business metrics."
    assert "Location:" not in res["text"]
    assert "Experience:" not in res["text"]
    assert "Salary:" not in res["text"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://careerviet.vn/vi/tim-viec-lam/job.html",
        "https://itviec.com/it-jobs/backend-developer",
        "https://127.0.0.1/job",
        "http://127.0.0.1:8000/api/health",
        "https://careerviet.vn.evil.com/job",
        "https://careerviet.vn:8443/job",
        "",
    ],
)
def test_rejects_disallowed_urls(bad_url):
    called = []

    def handler(req: httpx.Request) -> httpx.Response:
        called.append(str(req.url))
        return httpx.Response(200, text="should never be called")

    with _client_for(handler) as client:
        with pytest.raises(JDLinkError, match="Only CareerViet links can be read automatically"):
            fetch_jd(bad_url, client=client)

    assert called == []


def test_rejects_redirect_to_non_allowed_host_and_scheme_downgrade():
    seen_hosts: list[str] = []

    def bad_host_handler(req: httpx.Request) -> httpx.Response:
        seen_hosts.append(req.url.host)
        if req.url.host == "careerviet.vn":
            return httpx.Response(302, headers={"Location": "https://127.0.0.1/internal"})
        return httpx.Response(200, text="internal secret")

    with _client_for(bad_host_handler) as client:
        with pytest.raises(JDLinkError, match="Only CareerViet links can be read automatically"):
            fetch_jd(JOB_URL, client=client)

    assert seen_hosts == ["careerviet.vn"]

    def downgrade_handler(req: httpx.Request) -> httpx.Response:
        if req.url.scheme == "https":
            return httpx.Response(302, headers={"Location": "http://careerviet.vn/insecure"})
        return httpx.Response(200, text="insecure")

    with _client_for(downgrade_handler) as client:
        with pytest.raises(JDLinkError, match="Only CareerViet links can be read automatically"):
            fetch_jd(JOB_URL, client=client)


def test_allows_redirect_within_allowed_hosts():
    page = _make_html(json.dumps(_sample_posting(validThrough="2099-01-01")))

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "careerviet.vn":
            return httpx.Response(301, headers={"Location": "https://www.careerviet.vn/vi/tim-viec-lam/job.html"})
        return httpx.Response(200, text=page)

    with _client_for(handler) as client:
        res = fetch_jd(JOB_URL, client=client)

    assert res["source"] == "www.careerviet.vn"
    assert "Senior Backend Engineer" in res["text"]


def test_blocked_pages_and_missing_job_posting_and_size_limit():
    with _client_for(lambda req: httpx.Response(403, text="Forbidden")) as client:
        with pytest.raises(JDLinkError, match="This site blocked automatic reading"):
            fetch_jd(JOB_URL, client=client)

    with _client_for(lambda req: httpx.Response(429, text="Too Many Requests")) as client:
        with pytest.raises(JDLinkError, match="This site blocked automatic reading"):
            fetch_jd(JOB_URL, client=client)

    challenge = "<html><head><title>Just a moment...</title></head><body>Checking browser</body></html>"
    with _client_for(lambda req: httpx.Response(200, text=challenge)) as client:
        with pytest.raises(JDLinkError, match="This site blocked automatic reading"):
            fetch_jd(JOB_URL, client=client)

    no_job = "<html><head><title>Home</title></head><body><p>Welcome</p></body></html>"
    with _client_for(lambda req: httpx.Response(200, text=no_job)) as client:
        with pytest.raises(JDLinkError, match="No job posting found"):
            fetch_jd(JOB_URL, client=client)

    oversized = b"x" * (jd_link.MAX_BYTES + 1)
    with _client_for(lambda req: httpx.Response(200, content=oversized)) as client:
        with pytest.raises(JDLinkError, match="too large"):
            fetch_jd(JOB_URL, client=client)


def test_api_jd_fetch_endpoint_success_400_and_502(monkeypatch):
    from src.api.app import app

    client = TestClient(app)

    monkeypatch.setattr(
        jd_link,
        "fetch_jd",
        lambda url: {"text": LONG_JD, "title": "Senior Engineer", "source": "careerviet.vn", "expired": False},
    )
    ok = client.post("/api/jd/fetch", data={"url": JOB_URL})
    assert ok.status_code == 200
    assert ok.json() == {
        "text": LONG_JD,
        "title": "Senior Engineer",
        "source": "careerviet.vn",
        "expired": False,
    }

    def raise_link_err(url):
        raise JDLinkError("Only CareerViet links can be read automatically. Paste the JD text instead.")

    monkeypatch.setattr(jd_link, "fetch_jd", raise_link_err)
    bad = client.post("/api/jd/fetch", data={"url": "https://itviec.com/job"})
    assert bad.status_code == 400
    assert "Only CareerViet links" in bad.json()["detail"]

    def raise_network_err(url):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(jd_link, "fetch_jd", raise_network_err)
    err = client.post("/api/jd/fetch", data={"url": JOB_URL})
    assert err.status_code == 502
    assert err.json()["detail"] == "Could not reach the page. Paste the JD text instead."


def test_api_jd_fetch_rejects_text_the_matcher_would_refuse(monkeypatch):
    from src.api.app import app

    monkeypatch.setattr(jd_link, "fetch_jd", lambda url: {"text": "Data Analyst", "title": "Data Analyst",
                                                          "source": "careerviet.vn", "expired": False})
    r = TestClient(app).post("/api/jd/fetch", data={"url": JOB_URL})
    assert r.status_code == 400 and "Paste the JD text instead" in r.json()["detail"]
