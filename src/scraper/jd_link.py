"""Fetch a job description from a CareerViet job link via the page's JSON-LD JobPosting block."""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from typing import Any

import httpx

ALLOWED_HOSTS = {"careerviet.vn", "www.careerviet.vn"}
MAX_BYTES = 5 * 1024 * 1024
TIMEOUT_SECONDS = 15.0
MAX_REDIRECTS = 3

MSG_NOT_ALLOWED = "Only CareerViet links can be read automatically. Paste the JD text instead."
MSG_BLOCKED = "This site blocked automatic reading. Paste the JD text instead."
MSG_NOT_FOUND = "No job posting found on this page. Paste the JD text instead."
MSG_TOO_LARGE = "This page is too large to read automatically. Paste the JD text instead."

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/131.0 Safari/537.36",
    "Accept-Language": "vi,en;q=0.8",
}
LD_JSON = re.compile(r"<script[^>]*application/ld\+json[^>]*>(.*?)</script>", re.I | re.S)


class JDLinkError(ValueError):
    """User-facing reason a job link cannot be read."""


def _check_url(url: httpx.URL) -> None:
    """SSRF guard, run on the first request and on every redirect hop."""
    if url.scheme != "https" or (url.host or "").lower() not in ALLOWED_HOSTS or url.port not in (None, 443) \
            or url.userinfo:
        raise JDLinkError(MSG_NOT_ALLOWED)


def _text(value: Any) -> str:
    """HTML or plain string -> plain text: block tags become line breaks, at most one blank line in a row."""
    if not isinstance(value, str):
        return ""
    value = html.unescape(value)  # CareerViet sometimes escapes the tags themselves
    value = re.sub(r"<br\s*/?>|</?(p|div|ul|ol|h\d)\b[^>]*>", "\n", value, flags=re.I)
    value = re.sub(r"<li\b[^>]*>", "\n", value, flags=re.I)
    value = html.unescape(re.sub(r"<[^>]+>", "", value)).replace("\xa0", " ")
    lines = [" ".join(line.split()) for line in value.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _one_line(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(dict.fromkeys(filter(None, map(_one_line, value))))
    return " ".join(_text(value).split()).replace('"', "")  # CareerViet sends employmentType as '"FULL_TIME"'


def _salary(salary: Any) -> str:
    if not isinstance(salary, dict):
        return _one_line(salary)
    value = salary.get("value")
    if not isinstance(value, dict):
        return _one_line(value)
    low, high = value.get("minValue"), value.get("maxValue")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and high > 0:
        amount = f"{low:,.0f} - {high:,.0f}" if low != high else f"{low:,.0f}"
        unit = _one_line(value.get("unitText")).lower()
        return " ".join(filter(None, [amount, _one_line(salary.get("currency")), f"/ {unit}" if unit else ""]))
    return _one_line(value.get("value"))  # e.g. "Cạnh tranh" (negotiable)


def _job_posting(page: str) -> dict | None:
    for block in LD_JSON.findall(page):
        try:
            data = json.loads(block.strip(), strict=False)
        except ValueError:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for item in items:
            if isinstance(item, dict) and item.get("@type") == "JobPosting":
                return item
    return None


def _expired(valid_through: Any) -> bool:
    try:
        end = datetime.fromisoformat(str(valid_through).replace("Z", "+00:00"))
    except ValueError:
        return False
    if len(str(valid_through)) == 10:  # date only: the posting is open until the end of that day
        end = end.replace(hour=23, minute=59, second=59)
    return (end if end.tzinfo else end.replace(tzinfo=timezone.utc)) < datetime.now(timezone.utc)


def _jd_text(post: dict) -> str:
    exp, edu, place = post.get("experienceRequirements"), post.get("educationRequirements"), post.get("jobLocation")
    places = place if isinstance(place, list) else [place]
    location = _one_line([(p.get("address") or {}).get("addressRegion") for p in places
                          if isinstance(p, dict) and isinstance(p.get("address"), dict)])
    meta = " | ".join(f"{k}: {v}" for k, v in (("Location", location), ("Industry", _one_line(post.get("industry"))),
                                               ("Type", _one_line(post.get("employmentType")))) if v)
    lines = [_one_line(post.get("title")), meta,
             f"Experience: {_one_line(exp.get('description') if isinstance(exp, dict) else exp)}",
             f"Education: {_one_line((edu.get('alternateName') or edu.get('credentialCategory')) if isinstance(edu, dict) else edu)}",
             f"Salary: {_salary(post.get('baseSalary'))}"]
    head = "\n".join(line for line in lines if line and not line.endswith(": "))
    return "\n\n".join(filter(None, [head, _text(post.get("description"))]))


def fetch_jd(url: str, client: httpx.Client | None = None) -> dict:
    """Fetch an allowed CareerViet job link -> {text, title, source, expired}. Raises JDLinkError with a user message."""
    try:
        start = httpx.URL(url.strip())
    except (httpx.InvalidURL, TypeError) as exc:
        raise JDLinkError(MSG_NOT_ALLOWED) from exc
    _check_url(start)
    guard = lambda request: _check_url(request.url)  # noqa: E731
    owned = client is None
    client = client or httpx.Client(headers=HEADERS, timeout=TIMEOUT_SECONDS, max_redirects=MAX_REDIRECTS)
    client.event_hooks["request"] = [*client.event_hooks.get("request", []), guard]
    try:
        with client.stream("GET", start, headers=HEADERS, follow_redirects=True) as resp:
            if resp.status_code in (403, 429):
                raise JDLinkError(MSG_BLOCKED)
            body = bytearray()
            for chunk in resp.iter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    raise JDLinkError(MSG_TOO_LARGE)
            page = body.decode(resp.charset_encoding or "utf-8", errors="replace")
            status, host = resp.status_code, resp.url.host
    finally:
        client.event_hooks["request"] = [h for h in client.event_hooks["request"] if h is not guard]
        if owned:
            client.close()
    post = _job_posting(page) if status < 400 else None
    text = _jd_text(post) if post else ""
    if not text:
        if "just a moment" in page.lower():  # Cloudflare challenge page (only when no job was found)
            raise JDLinkError(MSG_BLOCKED)
        raise JDLinkError(MSG_NOT_FOUND if status < 400 or status in (404, 410) else
                          f"Could not read this page (HTTP {status}). Paste the JD text instead.")
    return {"text": text, "title": _one_line(post.get("title")), "source": host, "expired": _expired(post.get("validThrough"))}
