"""Free public sources read without a key: pages cited by the question, FRED series, Manifold."""
from __future__ import annotations

import csv
import io
import ipaddress
import json
import re
import socket
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser

CUT = "\n[... cut here: the end of this file was not read ...]"
# Parentheses belong to an address only when they are balanced, as in .../Mercury_(planet)
LINK = re.compile(r"https?://(?:[^\s<>\"'\]()|]+|\([^\s<>\"'\]()|]*\))+")
SKIP_HOSTS = ("metaculus.com", "polymarket.com", "x.com", "twitter.com", "youtube.com", "facebook.com")
AGENT = "Mozilla/5.0 (compatible; metaculus-forecasting-bot)"


def links(*texts: str) -> list[str]:
    """Addresses cited in the question, in order, without repeats."""
    out: list[str] = []
    for text in texts:
        for url in LINK.findall((text or "").replace("&amp;", "&")):
            url = url.rstrip(".,;:!?*_")
            try:
                host = (urllib.parse.urlsplit(url).hostname or "").lower()
            except ValueError:
                continue
            if not host or any(host == h or host.endswith("." + h) for h in SKIP_HOSTS):
                continue
            if url not in out:
                out.append(url)
    return out


def _public(url: str) -> bool:
    """Refuse addresses inside a private network: the text of a question is not trusted."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        found = socket.getaddrinfo(parts.hostname, None)
    except (OSError, UnicodeError):
        return False
    return bool(found) and all(ipaddress.ip_address(f[4][0]).is_global for f in found)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _public(newurl):
            raise OSError("redirected to a private address")
        fp.close()                          # its body, never needed, could be endless
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read(url: str, limit: int = 1_500_000, seconds: float = 15) -> tuple[str, str]:
    """(content type, text) of a public page."""
    if not _public(url):
        raise OSError("not a public address")
    opener = urllib.request.build_opener(_Redirects())
    parts = urllib.parse.urlsplit(url)      # accents and long dashes must be encoded
    keep = "%/:?@!$&'()*+,;=~"
    url = parts._replace(path=urllib.parse.quote(parts.path, keep),
                         query=urllib.parse.quote(parts.query, keep), fragment="").geturl()
    request = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept-Language": "en"})
    with opener.open(request, timeout=seconds) as response:
        kind = response.headers.get_content_type()
        charset = response.headers.get_content_charset() or "utf-8"
        if kind not in ("text/html", "text/plain", "text/csv", "application/json",
                        "application/csv", "application/xhtml+xml", "application/xml", "text/xml"):
            raise OSError(f"unreadable type {kind}")
        if (response.headers.get("Content-Encoding") or "identity").lower() != "identity":
            raise OSError("compressed page")
        raw, end = b"", time.monotonic() + 2 * seconds
        while len(raw) < limit and time.monotonic() < end:     # a page may arrive very slowly
            block = response.read1(65536)
            if not block:
                break
            raw += block
        else:                               # no "break": the end was not reached
            raw += CUT.encode()
    try:
        return kind, raw.decode(charset, "replace")
    except LookupError:
        return kind, raw.decode("utf-8", "replace")


class _Text(HTMLParser):
    ALWAYS = {"script", "style", "noscript", "svg", "template"}
    HIDDEN = ALWAYS | {"nav", "footer", "header"}
    BREAKS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "table", "section", "article"}

    def __init__(self, hide: set[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.hide = hide
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.hide:
            self.hidden += 1
        elif tag in self.BREAKS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.hide and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def page_text(kind: str, raw: str) -> str:
    if "html" not in kind:
        return _tidy(raw)
    raw, cut = raw.removesuffix(CUT), raw.endswith(CUT)     # it could be lost inside a tag cut in two
    text = ""
    for hide in (_Text.HIDDEN, _Text.ALWAYS):   # some pages never close their header: read them again
        parser = _Text(hide)
        parser.feed(raw)
        text = _tidy("".join(parser.parts))
        if len(text) >= 200:
            break
    return text + CUT if cut else text


def _tidy(raw: str) -> str:
    lines = (re.sub(r"[ \t\r\f\v\u00a0]+", " ", line).strip(" |") for line in raw.split("\n"))
    return "\n".join(line for line in lines if line)


def shorten(text: str, most: int) -> str:
    """Keep the start and the end: the latest figures of a long table are often at its end."""
    if len(text) <= most:
        return text
    return text[:most // 2] + "\n[... the middle of this page is left out ...]\n" + text[-(most // 2):]


def fred_series(url: str) -> str | None:
    parts = urllib.parse.urlsplit(url)
    if (parts.hostname or "").lower() not in ("fred.stlouisfed.org", "www.fred.stlouisfed.org"):
        return None
    found = re.search(r"/(?:series|data)/([A-Za-z0-9_]+)", parts.path)
    name = found.group(1) if found else urllib.parse.parse_qs(parts.query).get("id", [""])[0]
    return name.upper() if re.fullmatch(r"[A-Za-z0-9_]{2,40}", name or "") else None


def fred(series: str, reader=read) -> str:
    """Latest values of a FRED series, with a few figures on how much it usually moves."""
    address = "https://fred.stlouisfed.org/graph/fredgraph.csv?" + urllib.parse.urlencode(
        {"id": series, "cosd": "1990-01-01"})
    _, raw = reader(address)
    rows = [(r[0], float(r[1])) for r in csv.reader(io.StringIO(raw))
            if len(r) > 1 and re.fullmatch(r"\d{4}-\d\d-\d\d", r[0]) and _is_number(r[1])]
    if len(rows) < 3:
        raise OSError("no usable data")
    recent = rows[-30:]
    window = rows[-261:]
    changes = sorted(abs(b[1] - a[1]) for a, b in zip(window, window[1:]))
    lines = [f"FRED series {series}: last {len(recent)} observations (date value)"]
    lines += [f"{d} {v:g}" for d, v in recent]
    lines.append(f"Absolute change between two observations, last {len(changes)}: median "
                 f"{changes[len(changes) // 2]:g}, 90th percentile {changes[int(len(changes) * .9)]:g}, "
                 f"largest {changes[-1]:g}")
    return "\n".join(lines)


def _is_number(text: str) -> bool:
    try:
        return float(text) == float(text)
    except ValueError:
        return False


def cited_pages(urls: list[str], most: int = 3, characters: int = 6000, reader=read) -> list[tuple[str, str]]:
    """Text of the pages the question cites. A page that cannot be read is simply left out."""
    out = []
    for url in urls[:6]:
        if len(out) >= most:
            break
        try:
            series = fred_series(url)
            text = fred(series, reader) if series else page_text(*reader(url))
        except Exception:                   # any page can be broken in its own way
            continue
        if len(text) >= 200 or series:      # a shorter text is usually a blocked page
            out.append((url, shorten(text, characters)))
    return out


def _closing(milliseconds) -> str:
    try:
        return f", closes {datetime.fromtimestamp(milliseconds / 1000, timezone.utc):%d %B %Y}"
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def manifold(terms: list[str], reader=read) -> list[str]:
    """Open play-money markets on the same subject, as context only."""
    seen, out = set(), []
    for term in terms[:3]:
        query = urllib.parse.urlencode({"term": term[:80], "limit": 5, "filter": "open"})
        try:
            _, raw = reader("https://api.manifold.markets/v0/search-markets?" + query)
            markets = json.loads(raw)
        except Exception:
            continue
        for m in markets if isinstance(markets, list) else []:
            if m.get("id") in seen or not isinstance(m.get("probability"), (int, float)):
                continue
            if (m.get("uniqueBettorCount") or 0) < 10:
                continue
            seen.add(m.get("id"))
            out.append(f"{m['probability']:.0%} | {str(m.get('question'))[:160]} "
                       f"({m.get('uniqueBettorCount')} traders{_closing(m.get('closeTime'))})")
    return out[:6]
