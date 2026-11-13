"""Built-in keyless ``web_extract`` provider: a plain HTTP GET, HTML to Markdown.

It is the last rung of the extract ladder (``agent.web_search_registry``), so ``web_extract``
works on an install with no web credentials and no reachable keyless vendor. It never joins an
availability walk or the keyless ring; only an explicit ``web.extract_backend: http-fetch`` or the
empty ladder reaches it. Every request is SSRF-guarded at connect time, redirects are followed by
hand so each hop passes the SSRF and website-policy gates, and the body is size-capped.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from typing import Any, Optional
from urllib.parse import urljoin

from agent.web_search_provider import WebSearchProvider

logger = logging.getLogger(__name__)

HTTP_FETCH_NAME = "http-fetch"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
MAX_TEXT_BYTES = 10 * 1024 * 1024
MAX_PDF_BYTES = 30 * 1024 * 1024
MAX_REDIRECTS = 5
_TIMEOUT_S = 20.0
_MAX_WORKERS = 5

_HTML_TYPES = ("text/html", "application/xhtml+xml")
_TEXT_TYPES = ("application/json", "application/xml", "application/ld+json", "application/rss+xml",
               "application/atom+xml", "application/javascript")
_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "iframe", "head", "canvas"})
_BLOCK_TAGS = frozenset({
    "p", "div", "section", "article", "main", "header", "footer", "aside", "nav", "ul", "ol", "table",
    "tr", "form", "figure", "figcaption", "details", "summary", "dl", "dt", "dd", "hr", "address",
})
_CHARSET_RE = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9_\-]+)""", re.IGNORECASE)


class _HtmlToMarkdown(HTMLParser):
    """Small stdlib HTML to Markdown converter: headings, paragraphs, lists, links, code, tables."""

    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title = ""
        self._in_title = False
        self._skip = 0
        self._main = 0
        self._pre = 0
        self._href: list[Optional[str]] = []
        self._lists: list[list] = []  # [ordered, counter]
        self._out: list[tuple[bool, str]] = []  # (inside main/article, text)

    # -- output helpers
    def _emit(self, text: str) -> None:
        self._out.append((self._main > 0, text))

    def _break(self, n: int = 2) -> None:
        self._emit("\n" * n)

    # -- parser events
    def handle_starttag(self, tag: str, attrs: list) -> None:
        a = dict(attrs)
        if tag == "title":
            self._in_title = True
        if tag in _SKIP_TAGS:
            self._skip += 1
            return
        if self._skip:
            return
        if tag in ("main", "article"):
            self._main += 1
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._break()
            self._emit("#" * int(tag[1]) + " ")
        elif tag == "br":
            self._emit("\n")
        elif tag == "li":
            self._break(1)
            self._emit("  " * max(len(self._lists) - 1, 0))
            if self._lists and self._lists[-1][0]:
                self._lists[-1][1] += 1
                self._emit(f"{self._lists[-1][1]}. ")
            else:
                self._emit("- ")
        elif tag in ("ul", "ol"):
            self._break()
            self._lists.append([tag == "ol", 0])
        elif tag == "pre":
            self._break()
            self._emit("```\n")
            self._pre += 1
        elif tag == "code" and not self._pre:
            self._emit("`")
        elif tag in ("strong", "b"):
            self._emit("**")
        elif tag in ("em", "i"):
            self._emit("*")
        elif tag == "blockquote":
            self._break()
            self._emit("> ")
        elif tag == "a":
            href = (a.get("href") or "").strip()
            keep = href and not href.lower().startswith(("javascript:", "#", "mailto:", "tel:"))
            self._href.append(urljoin(self.base_url, href) if keep else None)
            if keep:
                self._emit("[")
        elif tag == "img":
            alt = (a.get("alt") or "").strip()
            src = (a.get("src") or "").strip()
            if src:
                self._emit(f"![{alt}]({urljoin(self.base_url, src)})")
        elif tag in ("td", "th"):
            self._emit(" | ")
        elif tag in _BLOCK_TAGS:
            self._break()

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in _SKIP_TAGS:
            self._skip = max(self._skip - 1, 0)
            return
        if self._skip:
            return
        if tag in ("main", "article"):
            self._main = max(self._main - 1, 0)
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6", "blockquote"):
            self._break()
        elif tag in ("ul", "ol"):
            if self._lists:
                self._lists.pop()
            self._break()
        elif tag == "pre":
            self._pre = max(self._pre - 1, 0)
            self._emit("\n```")
            self._break()
        elif tag == "code" and not self._pre:
            self._emit("`")
        elif tag in ("strong", "b"):
            self._emit("**")
        elif tag in ("em", "i"):
            self._emit("*")
        elif tag == "a" and self._href:
            href = self._href.pop()
            if href:
                self._emit(f"]({href})")
        elif tag in _BLOCK_TAGS:
            self._break()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        if self._pre:
            self._emit(data)
        else:
            text = re.sub(r"\s+", " ", data)
            if text.strip() or (text and self._out and not self._out[-1][1].endswith(("\n", " "))):
                self._emit(text)

    def markdown(self) -> str:
        main = "".join(t for inside, t in self._out if inside)
        text = main if len(main.strip()) >= 200 else "".join(t for _, t in self._out)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def html_to_markdown(html: str, base_url: str = "") -> tuple[str, str]:
    """``(title, markdown)`` for an HTML document."""
    parser = _HtmlToMarkdown(base_url)
    parser.feed(html)
    parser.close()
    return re.sub(r"\s+", " ", parser.title).strip(), parser.markdown()


def _decode(data: bytes, header_charset: Optional[str]) -> str:
    candidates = []
    if header_charset:
        candidates.append(header_charset)
    meta = _CHARSET_RE.search(data[:4096])
    if meta:
        candidates.append(meta.group(1).decode("ascii", "ignore"))
    candidates.append("utf-8")
    for charset in candidates:
        try:
            return data.decode(charset)
        except (LookupError, UnicodeDecodeError):
            continue
    return data.decode("utf-8", "replace")


def _header_charset(content_type: str) -> Optional[str]:
    match = re.search(r"charset\s*=\s*[\"']?([A-Za-z0-9_\-]+)", content_type, re.IGNORECASE)
    return match.group(1) if match else None


class HttpFetchProvider(WebSearchProvider):
    """Plain HTTP fetch. Extract-only, no credentials, never autodetected."""

    name = HTTP_FETCH_NAME
    display_name = "HTTP fetch"

    def is_available(self) -> bool:
        # Not a walk member: the registry reaches it only as the explicit pin or the last rung.
        return False

    def is_keyless_available(self) -> bool:
        # Readiness probes (tool check_fn, doctor) count it as a working keyless extractor.
        return True

    def supports_search(self) -> bool:
        return False

    def supports_extract(self) -> bool:
        return True

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        return {"success": False, "error": "http-fetch cannot search; it only fetches URLs"}

    def get_setup_schema(self) -> dict[str, Any]:
        return {"name": "HTTP fetch", "badge": "free · no key", "tag": "Plain HTTP GET of the page, HTML to Markdown.",
                "env_vars": []}

    # -- extract
    def extract(self, urls: list[str], format: Optional[str] = None, **kwargs: Any) -> list[dict[str, Any]]:
        if len(urls) <= 1:
            return [self._fetch_one(u, format) for u in urls]
        with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(urls))) as pool:
            return list(pool.map(lambda u: self._fetch_one(u, format), urls))

    def _fetch_one(self, url: str, format: Optional[str]) -> dict[str, Any]:
        from plugins.web._common import page_error
        try:
            return self._fetch(url, format)
        except Exception as exc:
            logger.warning("http-fetch of %s failed: %s", url, exc)
            return page_error(url, f"HTTP fetch failed: {exc}")

    def _fetch(self, url: str, format: Optional[str]) -> dict[str, Any]:
        import httpx

        from plugins.web._common import document, origin_http_error, page_error
        from tools.url_safety import create_ssrf_safe_client, is_safe_url
        from tools.website_policy import check_website_access

        headers = {
            "User-Agent": BROWSER_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.9",
        }
        current = url
        with create_ssrf_safe_client(
            follow_redirects=False, headers=headers, timeout=httpx.Timeout(_TIMEOUT_S, connect=10.0)
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                with client.stream("GET", current) as response:
                    if response.is_redirect and response.headers.get("location"):
                        current = urljoin(str(response.url), response.headers["location"])
                        if not is_safe_url(current):
                            return page_error(url, "Blocked: URL targets a private or internal network address")
                        if check_website_access(current):
                            return page_error(url, "Blocked: redirect target is blocked by the website policy")
                        continue
                    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    cap = MAX_PDF_BYTES if content_type == "application/pdf" else MAX_TEXT_BYTES
                    body = bytearray()
                    truncated = False
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > cap:
                            del body[cap:]
                            truncated = True
                            break
                    status, final_url = response.status_code, str(response.url)
                    charset = _header_charset(response.headers.get("content-type", ""))
                break
            else:
                return page_error(url, f"Too many redirects (more than {MAX_REDIRECTS})")

        data = bytes(body)
        if data.startswith(b"%PDF-") or content_type == "application/pdf":
            if truncated:
                return page_error(url, f"PDF larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")
            title, content = "", self._pdf_text(data)
        elif content_type in _HTML_TYPES or (not content_type and b"<html" in data[:2048].lower()):
            html = _decode(data, charset)
            title, content = ("", html) if format == "html" else html_to_markdown(html, final_url)
        elif content_type.startswith("text/") or content_type in _TEXT_TYPES or not content_type:
            title, content = "", _decode(data, charset)
        else:
            return page_error(url, f"Unsupported content type: {content_type}")
        if truncated:
            content += f"\n\n[Truncated: the page is larger than {cap // (1024 * 1024)} MB]"
        entry = document(final_url, title, content, source_url=url)
        if error := origin_http_error(status):
            entry["error"] = error
        return entry

    @staticmethod
    def _pdf_text(data: bytes) -> str:
        from tools.read_extract import ExtractionError, extract_document_bytes
        try:
            return extract_document_bytes(data, "page.pdf")
        except ExtractionError as exc:
            raise ValueError(f"cannot read the PDF: {exc}") from exc


def http_fetch_provider() -> HttpFetchProvider:
    return HttpFetchProvider()
