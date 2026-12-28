import os
import io
import json
import re
import socket
import ipaddress
import time
import threading
import urllib.request
import urllib.error
from urllib.parse import urlparse, urljoin
from html import unescape
from html.parser import HTMLParser

from fastapi import FastAPI, Query, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ddgs import DDGS
from pypdf import PdfReader


# ============================================================
# APPLICATION
# ============================================================

VERSION = "0.16"

app = FastAPI(title="ToneHunter AI", version=VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

MAX_SOURCES = 12
MAX_PAGE_FETCHES = 6
MAX_PAGE_TEXT = 1800
MAX_DOWNLOAD_SIZE = 1_000_000
PAGE_TIMEOUT = 10
MAX_REQUEST_BODY = 10_000
MAX_CONCURRENT_RESEARCH = 2

AMPLITUBE_PDF_URL = (
    "https://www.ikmultimedia.com/products/include/at5/"
    "gear_list_pdf/AmpliTube_5_MAX_gear.pdf"
)
AMPLITUBE_PRODUCT_URL = (
    "https://www.ikmultimedia.com/products/amplitube5/"
)

AMPLITUBE_ADVERTISED_COUNTS = {
    "STOMP": 111,
    "AMP": 111,
    "CAB": 106,
    "SPEAKER": 33,
    "MIC": 18,
    "RACK": 48,
    "ROOM": 8,
}

AMPLITUBE_EXPECTED_TOTAL = 435

NEURAL_CATALOG_URL = "https://neuraldsp.com/plugins"
NEURAL_PRODUCT_ROOT = "https://neuraldsp.com"

NOLLY_X_PRODUCT = {
    "name": "Archetype: Nolly X",
    "slug": "archetype-nolly",
    "aliases": [
        "Archetype: Nolly X",
        "Archetype Nolly X",
        "Archetype: Nolly",
        "Archetype Nolly",
        "Original Nolly",
        "Nolly",
    ],
    "product_url": "https://neuraldsp.com/plugins/archetype-nolly",
    "source_url": NEURAL_CATALOG_URL,
    "image_url": None,
    "catalog_status": (
        "Verified fallback product; live catalog listing may be unavailable"
    ),
    "catalog_status_code": "verified_fallback",
    "name_source": "known_product_fallback",
    "preferred_for_legacy_alias": True,
    "version_note": (
        "Current Nolly X product is preferred when matching "
        "the legacy Archetype: Nolly name."
    ),
}

NEURAL_ALIASES = {
    "archetype nolly": {
        "preferred_name": "Archetype: Nolly X",
        "preferred_slug": "archetype-nolly",
        "note": (
            "Original Nolly name is recognized; prefer Nolly X "
            "when available."
        ),
    }
}

BLOCKED_DOMAINS = {
    "doubleclick.net",
    "googleadservices.com",
    "adservice.google.com",
    "bing.com",
    "amazon-adsystem.com",
}

RELEVANCE_TERMS = {
    "guitar", "guitarist", "amp", "amplifier", "cabinet",
    "speaker", "pickup", "pedal", "recording", "studio",
    "producer", "engineer", "rig", "tone", "neural",
    "plugin", "nam", "capture", "microphone", "equipment",
    "interview", "gear", "distortion", "effects",
}

CATALOG_CACHE_SECONDS = 6 * 60 * 60

_catalog_lock = threading.Lock()

_research_semaphore = threading.BoundedSemaphore(
    MAX_CONCURRENT_RESEARCH
)

_catalog_cache = {
    "amplitube": {
        "loaded_at": 0,
        "data": None,
        "error": None,
    },
    "neural": {
        "loaded_at": 0,
        "data": None,
        "error": None,
    },
}

_rate_lock = threading.Lock()
_rate_data = {}

RATE_WINDOW_SECONDS = 60
RATE_MAX_REQUESTS = 8


# ============================================================
# BASIC ENDPOINTS AND REQUEST PROTECTION
# ============================================================

@app.get("/")
def home():
    return {
        "app": "ToneHunter AI",
        "status": "live",
        "version": VERSION,
        "catalog": "/api/catalog",
    }


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "app": "ToneHunter AI",
        "version": VERSION,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
        "primary_model": MODEL,
        "backup_model": GROQ_MODEL,
        "full_page_research": True,
        "max_page_fetches": MAX_PAGE_FETCHES,
        "search_provider": "DDGS",
        "search_fallbacks": ["auto", "bing", "google", "brave"],
        "gear_catalog": "/api/catalog",
        "max_concurrent_research": MAX_CONCURRENT_RESEARCH,
    }


def check_rate_limit(request):
    """Basic per-IP in-memory request limit."""

    client_ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    now = time.time()

    with _rate_lock:
        history = _rate_data.get(client_ip, [])

        history = [
            stamp for stamp in history
            if now - stamp < RATE_WINDOW_SECONDS
        ]

        if len(history) >= RATE_MAX_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail=(
                    "Too many research requests. "
                    "Please wait a minute."
                ),
            )

        history.append(now)
        _rate_data[client_ip] = history

        if len(_rate_data) > 2000:
            for ip in list(_rate_data):
                _rate_data[ip] = [
                    stamp for stamp in _rate_data[ip]
                    if now - stamp < RATE_WINDOW_SECONDS
                ]

                if not _rate_data[ip]:
                    del _rate_data[ip]


# ============================================================
# TEXT AND URL HELPERS
# ============================================================

def clean_text(value, limit=600):
    value = unescape(str(value or ""))
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()[:limit]


def normalize_product_name(value):
    value = clean_text(value, 300).lower()
    value = value.replace("&", " and ")
    value = value.replace("™", "")
    value = value.replace("®", "")

    value = re.sub(
        r"[^a-z0-9]+",
        " ",
        value,
    )

    return re.sub(r"\s+", " ", value).strip()


def get_domain(url):
    try:
        return (
            urlparse(url).hostname or ""
        ).lower().removeprefix("www.")
    except Exception:
        return ""


def is_blocked_domain(domain):
    domain = domain.lower().removeprefix("www.")

    return any(
        domain == blocked or domain.endswith("." + blocked)
        for blocked in BLOCKED_DOMAINS
    )


def is_public_host(hostname):
    if not hostname:
        return False

    try:
        addresses = socket.getaddrinfo(
            hostname,
            None,
            type=socket.SOCK_STREAM,
        )

        if not addresses:
            return False

        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])

            if not ip.is_global:
                return False

        return True

    except Exception:
        return False


def is_valid_source_url(url):
    if not url:
        return False

    try:
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False

        if not parsed.hostname:
            return False

        if parsed.username or parsed.password:
            return False

        if parsed.port and parsed.port not in (80, 443):
            return False

        domain = parsed.hostname.lower().removeprefix("www.")

        if "." not in domain or is_blocked_domain(domain):
            return False

        blocked_paths = (
            "/aclk",
            "/pagead/",
            "/ads/",
            "/adclick",
        )

        if any(
            path in parsed.path.lower()
            for path in blocked_paths
        ):
            return False

        if "googleadservices" in url.lower():
            return False

        if "doubleclick" in url.lower():
            return False

        return True

    except Exception:
        return False


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):

    def redirect_request(
        self,
        request,
        response,
        code,
        message,
        headers,
        newurl,
    ):
        destination = urljoin(request.full_url, newurl)

        if not is_valid_source_url(destination):
            raise urllib.error.URLError(
                "Redirect blocked by URL safety check."
            )

        if not is_public_host(
            urlparse(destination).hostname
        ):
            raise urllib.error.URLError(
                "Redirect to a non-public host was blocked."
            )

        return super().redirect_request(
            request,
            response,
            code,
            message,
            headers,
            destination,
        )


def safe_download(
    url,
    max_bytes=MAX_DOWNLOAD_SIZE,
    accept="*/*",
    expected_type=None,
):
    if not is_valid_source_url(url):
        raise ValueError("Blocked URL")

    hostname = urlparse(url).hostname

    if not is_public_host(hostname):
        raise ValueError("Non-public destination blocked")

    opener = urllib.request.build_opener(
        SafeRedirectHandler()
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                f"Mozilla/5.0 (compatible; ToneHunterAI/{VERSION}; "
                "+https://tonehunter-research.onrender.com)"
            ),
            "Accept": accept,
            "Accept-Language": "en-US,en;q=0.8",
        },
        method="GET",
    )

    with opener.open(
        request,
        timeout=PAGE_TIMEOUT,
    ) as response:

        content_type = response.headers.get(
            "Content-Type",
            "",
        ).lower()

        if expected_type:
            allowed = expected_type.split("|")

            if content_type and not any(
                item in content_type
                for item in allowed
            ):
                raise ValueError(
                    f"Unexpected content type: {content_type[:100]}"
                )

        raw = response.read(max_bytes + 1)

    if len(raw) > max_bytes:
        raise ValueError("Download exceeded size limit")

    return raw


# ============================================================
# WEBPAGE TEXT EXTRACTION
# ============================================================

class PageTextParser(HTMLParser):

    SKIP_TAGS = {
        "script", "style", "noscript", "svg", "iframe",
        "nav", "footer", "header", "aside", "form",
        "button", "select", "textarea", "template",
    }

    BLOCK_TAGS = {
        "p", "h1", "h2", "h3", "h4", "h5", "h6",
        "li", "blockquote", "figcaption",
        "div", "article", "section", "br", "tr",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)

        self.skip_depth = 0
        self.current_block = []
        self.blocks = []
        self.title_parts = []
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()

        if tag == "title":
            self.in_title = True

        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
            return

        if self.skip_depth:
            return

        if tag in self.BLOCK_TAGS:
            self.finish_block()

    def handle_endtag(self, tag):
        tag = tag.lower()

        if tag == "title":
            self.in_title = False

        if tag in self.SKIP_TAGS:
            if self.skip_depth:
                self.skip_depth -= 1
            return

        if self.skip_depth:
            return

        if tag in self.BLOCK_TAGS:
            self.finish_block()

    def handle_data(self, data):
        text = clean_text(data, 5000)

        if not text:
            return

        if self.in_title:
            self.title_parts.append(text)

        if not self.skip_depth:
            self.current_block.append(text)

    def finish_block(self):
        if self.current_block:
            text = clean_text(
                " ".join(self.current_block),
                5000,
            )

            if len(text) > 25:
                self.blocks.append(text)

            self.current_block = []

    def get_text(self):
        self.finish_block()

        title = clean_text(
            " ".join(self.title_parts),
            300,
        )

        paragraphs = []

        for block in self.blocks:
            if block not in paragraphs:
                paragraphs.append(block)

        return title, "\n".join(paragraphs)


# ============================================================
# FIXED FULL WEBPAGE FETCH FUNCTION
# ============================================================

def fetch_page_text(url):
    """
    Safely downloads and extracts readable text from a source page.

    Returns:
        (page_data, None) on success
        (None, error_message) on failure
    """

    try:
        if not url:
            return None, "Missing source URL"

        if not is_valid_source_url(url):
            return None, "Source URL failed safety validation"

        raw = safe_download(
            url,
            max_bytes=1_500_000,
            accept=(
                "text/html,application/xhtml+xml,"
                "application/xml;q=0.9,*/*;q=0.8"
            ),
            expected_type=(
                "text/html|application/xhtml+xml"
            ),
        )

        if not raw:
            return None, "Source page returned empty content"

        html = raw.decode(
            "utf-8",
            errors="replace",
        )

        parser = PageTextParser()

        try:
            parser.feed(html)
            parser.close()

        except Exception as error:
            return None, (
                "HTML parsing failed: "
                + str(error)[:200]
            )

        page_title, page_text = parser.get_text()

        if not page_text:
            return None, "No readable page text was extracted"

        page_text = clean_text(
            page_text,
            100_000,
        )

        page_text = page_text[:MAX_PAGE_TEXT]

        return {
            "page_title": page_title,
            "page_text": page_text,
            "source_url": url,
            "extraction_status": "success",
        }, None

    except urllib.error.HTTPError as error:
        return None, f"HTTP {error.code}: {error.reason}"

    except urllib.error.URLError as error:
        return None, (
            "Source could not be reached: "
            + str(error.reason)[:200]
        )

    except Exception as error:
        return None, (
            "Page extraction error: "
            + str(error)[:200]
        )


# ============================================================
# IMPROVED NEURAL DSP HTML PARSER
# ============================================================

class NeuralCatalogParser(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)

        self.links = []
        self.headings = []
        self.meta = {}

        self._href = None
        self._anchor_text = []

        self._heading_tag = None
        self._heading_text = []

        self._script_type = None
        self._script_parts = []
        self.structured_data = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attributes = dict(attrs)

        if tag == "a":
            href = attributes.get("href", "")

            if href:
                self._href = href
                self._anchor_text = []

        if re.fullmatch(r"h[1-6]", tag):
            self._heading_tag = tag
            self._heading_text = []

        if tag == "meta":
            key = (
                attributes.get("property")
                or attributes.get("name")
                or attributes.get("itemprop")
            )

            value = attributes.get("content")

            if key and value:
                self.meta[key.lower()] = clean_text(
                    value,
                    500,
                )

        if tag == "script":
            script_type = attributes.get(
                "type",
                "",
            ).lower()

            self._script_type = script_type
            self._script_parts = []

    def handle_data(self, data):
        text = clean_text(data, 1000)

        if not text:
            return

        if self._href is not None:
            self._anchor_text.append(text)

        if self._heading_tag is not None:
            self._heading_text.append(text)

        if self._script_type:
            self._script_parts.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()

        if tag == "a" and self._href is not None:
            self.links.append({
                "href": self._href,
                "text": clean_text(
                    " ".join(self._anchor_text),
                    300,
                ),
            })

            self._href = None
            self._anchor_text = []

        if (
            re.fullmatch(r"h[1-6]", tag)
            and self._heading_tag == tag
        ):
            heading = clean_text(
                " ".join(self._heading_text),
                300,
            )

            if heading:
                self.headings.append({
                    "tag": tag,
                    "text": heading,
                })

            self._heading_tag = None
            self._heading_text = []

        if tag == "script" and self._script_type:
            script_text = "".join(self._script_parts).strip()

            if (
                "ld+json" in self._script_type
                or "__next" in script_text[:100]
                or "application/json" in self._script_type
            ):
                if script_text:
                    self.structured_data.append(
                        script_text[:500_000]
                    )

            self._script_type = None
            self._script_parts = []


def slug_to_title(slug):
    words = (
        slug.replace("-", " ")
        .replace("_", " ")
        .split()
    )

    special = {
        "dsp": "DSP",
        "mesa": "Mesa",
        "boogie": "Boogie",
        "ii": "II",
        "iic": "IIC",
        "x": "X",
        "usa": "USA",
        "mk": "MK",
    }

    title = " ".join(words).title()

    for old, new in special.items():
        title = re.sub(
            r"\b" + re.escape(old) + r"\b",
            new,
            title,
            flags=re.IGNORECASE,
        )

    return title.replace(
        "Archetype ",
        "Archetype: ",
    )


def neural_product_aliases(name, slug):
    aliases = [
        name,
        slug.replace("-", " "),
    ]

    normalized = normalize_product_name(name)

    if "nolly" in normalized:
        aliases.extend([
            "Archetype Nolly",
            "Nolly",
            "Archetype: Nolly",
            "Archetype Nolly X",
            "Archetype: Nolly X",
            "Original Nolly",
        ])

    if "gojira" in normalized:
        aliases.extend([
            "Gojira",
            "Archetype Gojira",
        ])

    if "plini" in normalized:
        aliases.extend([
            "Plini",
            "Archetype Plini",
        ])

    if "petrucci" in normalized:
        aliases.extend([
            "Petrucci",
            "Archetype Petrucci",
        ])

    if normalized.endswith(" x"):
        aliases.append(
            re.sub(
                r"\s+x$",
                "",
                name,
                flags=re.IGNORECASE,
            )
        )

    return list(dict.fromkeys(
        alias for alias in aliases if alias
    ))


def extract_neural_structured_names(parser, slug):
    names = []

    for raw in parser.structured_data:
        try:
            data = json.loads(raw)
        except Exception:
            continue

        stack = [data]
        inspected = 0

        while stack and inspected < 5000:
            current = stack.pop()
            inspected += 1

            if isinstance(current, dict):
                current_url = str(
                    current.get("url")
                    or current.get("@id")
                    or ""
                ).lower()

                current_name = current.get("name")

                if (
                    current_name
                    and isinstance(current_name, str)
                    and slug in current_url
                ):
                    names.append(
                        clean_text(current_name, 200)
                    )

                for value in current.values():
                    if isinstance(value, (dict, list)):
                        stack.append(value)

            elif isinstance(current, list):
                for value in current:
                    if isinstance(value, (dict, list)):
                        stack.append(value)

    return list(dict.fromkeys(names))


def score_heading_for_slug(heading, slug):
    heading_norm = normalize_product_name(heading)
    slug_norm = normalize_product_name(
        slug.replace("-", " ")
    )

    if not heading_norm or not slug_norm:
        return 0

    if heading_norm == slug_norm:
        return 100

    slug_words = set(slug_norm.split())
    heading_words = set(heading_norm.split())

    overlap = len(slug_words.intersection(heading_words))

    if not slug_words:
        return 0

    return int(
        100 * overlap / len(slug_words)
    )


def find_neural_product_name(parser, slug, link_text):
    structured_names = extract_neural_structured_names(
        parser,
        slug,
    )

    if structured_names:
        return structured_names[0], "structured_data"

    heading_candidates = []

    for heading in parser.headings:
        score = score_heading_for_slug(
            heading["text"],
            slug,
        )

        if score >= 50:
            heading_candidates.append(
                (score, heading["text"])
            )

    if heading_candidates:
        heading_candidates.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return (
            heading_candidates[0][1],
            "page_heading",
        )

    link_text = clean_text(link_text, 200)

    generic_names = {
        "learn more",
        "buy now",
        "free trial",
        "details",
        "view product",
        "view more",
        "explore",
        "discover",
        "read more",
    }

    if (
        link_text
        and normalize_product_name(link_text)
        not in generic_names
        and len(link_text) > 3
    ):
        return link_text, "catalog_link_text"

    return slug_to_title(slug), "slug_inferred"


# ============================================================
# AMPLITUBE CATALOG
# ============================================================

def parse_amplitube_pdf(pdf_bytes):
    reader = PdfReader(io.BytesIO(pdf_bytes))

    items = {
        category: []
        for category in AMPLITUBE_ADVERTISED_COUNTS
    }

    current_category = None

    category_names = set(
        AMPLITUBE_ADVERTISED_COUNTS
    )

    ignored_prefixes = (
        "gear included",
        "page ",
        "document version",
        "latest update",
        "all specifications",
    )

    ignored_names = {
        "total",
        "number of models",
        "gear category",
        "column 1",
        "column 2",
        "column 3",
    }

    for page_number, page in enumerate(
        reader.pages,
        start=1,
    ):
        page_text = page.extract_text() or ""

        for raw_line in page_text.splitlines():
            line = clean_text(
                raw_line,
                500,
            ).strip(" |•\t\r\n")

            if not line:
                continue

            upper = re.sub(
                r"\s+",
                " ",
                line.upper(),
            ).strip()

            category_match = re.fullmatch(
                r"(STOMP|AMP|CAB|SPEAKER|MIC|RACK|ROOM)(?:\s+\d+)?",
                upper,
            )

            if category_match:
                current_category = category_match.group(1)
                continue

            if "|" in raw_line:
                candidates = [
                    clean_text(cell, 250).strip(" |•")
                    for cell in raw_line.split("|")
                ]

                candidates = [
                    item for item in candidates
                    if item
                ]

            else:
                candidates = [line]

            if candidates:
                first_upper = re.sub(
                    r"\s+",
                    " ",
                    candidates[0].upper(),
                ).strip()

                if first_upper in category_names:
                    current_category = first_upper
                    candidates = candidates[1:]

            for candidate in candidates:
                candidate = clean_text(
                    candidate,
                    200,
                ).strip(" |•")

                if not candidate:
                    continue

                if candidate.upper() in category_names:
                    current_category = candidate.upper()
                    continue

                if (
                    not current_category
                    or candidate.isdigit()
                ):
                    continue

                if candidate.lower().startswith(
                    ignored_prefixes
                ):
                    continue

                if candidate.lower() in ignored_names:
                    continue

                if (
                    len(candidate) <= 1
                    or candidate.startswith("#")
                ):
                    continue

                items[current_category].append({
                    "name": candidate,
                    "page": page_number,
                })

    cleaned_items = {}

    for category, entries in items.items():
        cleaned_items[category] = []

        for entry in entries:
            name = clean_text(
                entry["name"],
                200,
            ).strip(" |•")

            if not name or name.isdigit():
                continue

            if name.upper() == category:
                continue

            cleaned_items[category].append({
                "name": name,
                "page": entry["page"],
            })

    extracted_counts = {
        category: len(entries)
        for category, entries in cleaned_items.items()
    }

    extracted_total = sum(
        extracted_counts.values()
    )

    category_labels = {
        "STOMP": "Stompbox",
        "AMP": "Amplifier",
        "CAB": "Cabinet",
        "SPEAKER": "Speaker",
        "MIC": "Microphone",
        "RACK": "Rack effect",
        "ROOM": "Room",
    }

    records = []
    duplicate_diagnostics = {}

    for category, entries in cleaned_items.items():
        occurrences = {}

        for entry in entries:
            name = entry["name"]
            key = normalize_product_name(name)

            occurrences[key] = (
                occurrences.get(key, 0) + 1
            )

            records.append({
                "name": name,
                "category": category,
                "category_label": category_labels[category],
                "edition": "AmpliTube 5 MAX",
                "inventory_document": "AmpliTube 5 MAX v2",
                "source_url": AMPLITUBE_PDF_URL,
                "pdf_page": entry["page"],
                "occurrence": occurrences[key],
            })

        duplicates = {
            key: count
            for key, count in occurrences.items()
            if count > 1
        }

        if duplicates:
            duplicate_diagnostics[category] = duplicates

    category_discrepancies = {}

    for category, official_count in (
        AMPLITUBE_ADVERTISED_COUNTS.items()
    ):
        extracted = extracted_counts.get(
            category,
            0,
        )

        if extracted != official_count:
            category_discrepancies[category] = {
                "official": official_count,
                "extracted": extracted,
                "difference": extracted - official_count,
            }

    counts_match = (
        extracted_counts == AMPLITUBE_ADVERTISED_COUNTS
    )

    return {
        "edition": "AmpliTube 5 MAX",
        "inventory_document": "AmpliTube 5 MAX v2",
        "inventory_document_version": "5.10.4",
        "inventory_updated": "2025-03-27",
        "source_url": AMPLITUBE_PDF_URL,
        "product_url": AMPLITUBE_PRODUCT_URL,
        "official_advertised_total": AMPLITUBE_EXPECTED_TOTAL,
        "official_category_counts": dict(
            AMPLITUBE_ADVERTISED_COUNTS
        ),
        "extracted_total": extracted_total,
        "extracted_category_counts": extracted_counts,
        "complete_match": counts_match,
        "category_discrepancies": category_discrepancies,
        "duplicate_entries": duplicate_diagnostics,
        "refreshed_at_unix": int(time.time()),
        "status": (
            "Complete: extracted names match official category counts"
            if counts_match else
            "Partial extraction: extracted counts differ from "
            "one or more official category counts"
        ),
        "items": records,
    }


def load_amplitube_catalog(force=False):
    now = time.time()
    cached = _catalog_cache["amplitube"]

    if (
        not force
        and cached["data"] is not None
        and now - cached["loaded_at"] < CATALOG_CACHE_SECONDS
    ):
        return cached["data"]

    with _catalog_lock:
        cached = _catalog_cache["amplitube"]

        if (
            not force
            and cached["data"] is not None
            and time.time() - cached["loaded_at"] < CATALOG_CACHE_SECONDS
        ):
            return cached["data"]

        try:
            pdf_bytes = safe_download(
                AMPLITUBE_PDF_URL,
                max_bytes=8_000_000,
                accept="application/pdf,*/*",
                expected_type=(
                    "application/pdf|application/octet-stream"
                ),
            )

            data = parse_amplitube_pdf(pdf_bytes)

            _catalog_cache["amplitube"] = {
                "loaded_at": time.time(),
                "data": data,
                "error": None,
            }

            return data

        except Exception as error:
            if cached["data"] is not None:
                return cached["data"]

            fallback = {
                "edition": "AmpliTube 5 MAX",
                "inventory_document": "AmpliTube 5 MAX v2",
                "source_url": AMPLITUBE_PDF_URL,
                "product_url": AMPLITUBE_PRODUCT_URL,
                "official_advertised_total": AMPLITUBE_EXPECTED_TOTAL,
                "official_category_counts": dict(
                    AMPLITUBE_ADVERTISED_COUNTS
                ),
                "extracted_total": 0,
                "extracted_category_counts": {},
                "category_discrepancies": {},
                "duplicate_entries": {},
                "complete_match": False,
                "refreshed_at_unix": int(time.time()),
                "status": (
                    "Inventory download or parsing unavailable"
                ),
                "error": str(error)[:250],
                "items": [],
            }

            _catalog_cache["amplitube"] = {
                "loaded_at": time.time(),
                "data": fallback,
                "error": str(error)[:250],
            }

            return fallback


# ============================================================
# NEURAL DSP CATALOG
# ============================================================

def merge_nolly_x_product(products, live_found=False):
    merged = []
    found = False

    for product in products:
        if product.get("slug") == "archetype-nolly":
            if not found:
                live_product = dict(product)

                live_product["name"] = (
                    product.get("name")
                    or NOLLY_X_PRODUCT["name"]
                )

                live_product["aliases"] = list(
                    dict.fromkeys(
                        live_product.get("aliases", [])
                        + NOLLY_X_PRODUCT["aliases"]
                    )
                )

                live_product["catalog_status"] = (
                    "Listed on official Neural DSP catalog"
                )

                live_product["catalog_status_code"] = (
                    "live_catalog_listing"
                )

                merged.append(live_product)
                found = True

            continue

        merged.append(product)

    if not found:
        fallback = dict(NOLLY_X_PRODUCT)

        fallback["catalog_status"] = (
            "Verified fallback product; live catalog listing unavailable"
        )

        fallback["catalog_status_code"] = (
            "verified_fallback"
        )

        merged.append(fallback)

    return merged


def load_neural_catalog(force=False):
    now = time.time()
    cached = _catalog_cache["neural"]

    if (
        not force
        and cached["data"] is not None
        and now - cached["loaded_at"] < CATALOG_CACHE_SECONDS
    ):
        return cached["data"]

    with _catalog_lock:
        cached = _catalog_cache["neural"]

        if (
            not force
            and cached["data"] is not None
            and time.time() - cached["loaded_at"] < CATALOG_CACHE_SECONDS
        ):
            return cached["data"]

        products = []
        scrape_error = None

        try:
            raw = safe_download(
                NEURAL_CATALOG_URL,
                max_bytes=2_000_000,
                accept="text/html,application/xhtml+xml",
                expected_type=(
                    "text/html|application/xhtml+xml"
                ),
            )

            html = raw.decode(
                "utf-8",
                errors="replace",
            )

            parser = NeuralCatalogParser()
            parser.feed(html)

            product_links = {}
            seen = set()

            for link in parser.links:
                href = link.get("href", "")

                absolute = urljoin(
                    NEURAL_PRODUCT_ROOT,
                    href,
                )

                parsed = urlparse(absolute)

                if parsed.hostname not in {
                    "neuraldsp.com",
                    "www.neuraldsp.com",
                }:
                    continue

                match = re.match(
                    r"^/plugins/([a-z0-9-]+)/?$",
                    parsed.path,
                    flags=re.IGNORECASE,
                )

                if not match:
                    continue

                slug = match.group(1).lower()

                if slug in seen:
                    continue

                seen.add(slug)

                product_links[slug] = link.get(
                    "text",
                    "",
                )

            for slug, link_text in product_links.items():
                name, name_source = find_neural_product_name(
                    parser,
                    slug,
                    link_text,
                )

                product_url = (
                    f"{NEURAL_PRODUCT_ROOT}/plugins/{slug}"
                )

                if name_source == "slug_inferred":
                    catalog_status = (
                        "Product URL found; product name inferred from slug"
                    )

                    status_code = "slug_inferred"

                else:
                    catalog_status = (
                        "Listed on official Neural DSP catalog"
                    )

                    status_code = "live_catalog_listing"

                products.append({
                    "name": name,
                    "slug": slug,
                    "aliases": neural_product_aliases(
                        name,
                        slug,
                    ),
                    "product_url": product_url,
                    "source_url": NEURAL_CATALOG_URL,
                    "image_url": None,
                    "catalog_status": catalog_status,
                    "catalog_status_code": status_code,
                    "name_source": name_source,
                })

        except Exception as error:
            scrape_error = str(error)[:250]

        live_nolly_found = any(
            product.get("slug") == "archetype-nolly"
            and product.get("catalog_status_code")
            == "live_catalog_listing"
            for product in products
        )

        products = merge_nolly_x_product(
            products,
            live_found=live_nolly_found,
        )

        live_count = sum(
            1 for product in products
            if product.get("catalog_status_code")
            == "live_catalog_listing"
        )

        inferred_count = sum(
            1 for product in products
            if product.get("catalog_status_code")
            == "slug_inferred"
        )

        fallback_count = sum(
            1 for product in products
            if product.get("catalog_status_code")
            == "verified_fallback"
        )

        data = {
            "source_url": NEURAL_CATALOG_URL,
            "refreshed_at_unix": int(time.time()),
            "product_count": len(products),
            "live_catalog_count": live_count,
            "slug_inferred_count": inferred_count,
            "fallback_count": fallback_count,
            "products": products,
            "alias_rules": NEURAL_ALIASES,
            "status": (
                "Official catalog scraped; fallback product included"
                if not scrape_error else
                "Catalog scrape unavailable; fallback product included"
            ),
        }

        if scrape_error:
            data["scrape_error"] = scrape_error

        _catalog_cache["neural"] = {
            "loaded_at": time.time(),
            "data": data,
            "error": scrape_error,
        }

        return data


def get_catalog_bundle(force=False):
    amplitube = load_amplitube_catalog(
        force=force
    )

    neural = load_neural_catalog(
        force=force
    )

    return {
        "ok": True,
        "catalog_version": VERSION,
        "user_profile": {
            "amplitube_edition": "AmpliTube 5 MAX",
            "preferred_neural_version_policy": (
                "Prefer current X versions when available"
            ),
        },
        "neural_dsp": neural,
        "amplitube": amplitube,
    }


# ============================================================
# CATALOG SEARCH
# ============================================================

def search_catalog_items(query, catalog):
    query = clean_text(
        query,
        200,
    ).lower()

    if not query:
        return []

    matches = []

    terms = [
        term for term in re.findall(
            r"[\w'-]+",
            query,
        )
        if len(term) > 1
    ]

    for item in catalog.get("items", []):
        name = item.get("name", "")
        category = item.get("category_label", "")

        combined = f"{name} {category}".lower()

        if query in combined or (
            terms
            and all(term in combined for term in terms)
        ):
            matches.append(item)

    return matches[:100]


@app.get("/api/catalog")
def catalog():
    return get_catalog_bundle()


@app.get("/api/catalog/search")
def catalog_search(
    q: str = Query(
        ...,
        min_length=1,
        max_length=200,
    ),
    category: str = Query(
        "",
        max_length=30,
    ),
):
    bundle = get_catalog_bundle()

    query = clean_text(
        q,
        200,
    ).lower()

    amplitube_items = search_catalog_items(
        query,
        bundle["amplitube"],
    )

    if category:
        amplitube_items = [
            item for item in amplitube_items
            if (
                item.get("category", "").lower()
                == category.lower()
                or item.get("category_label", "").lower()
                == category.lower()
            )
        ]

    neural_matches = []

    for product in bundle["neural_dsp"].get(
        "products",
        [],
    ):
        searchable = " ".join(
            [product.get("name", "")]
            + product.get("aliases", [])
        )

        searchable_normalized = normalize_product_name(
            searchable
        )

        query_normalized = normalize_product_name(
            query
        )

        terms = query_normalized.split()

        if (
            query_normalized in searchable_normalized
            or (
                terms
                and all(
                    term in searchable_normalized
                    for term in terms
                )
            )
        ):
            neural_matches.append(product)

    return {
        "ok": True,
        "query": q,
        "neural_dsp_matches": neural_matches,
        "amplitube_matches": amplitube_items,
        "amplitube_inventory_status": (
            bundle["amplitube"].get("status")
        ),
        "neural_catalog_status": (
            bundle["neural_dsp"].get("status")
        ),
        "sources": {
            "neural_dsp": NEURAL_CATALOG_URL,
            "amplitube": AMPLITUBE_PDF_URL,
        },
    }


# ============================================================
# NEURAL DSP VALIDATION
# ============================================================

def get_verified_neural_products(catalog_bundle=None):
    if catalog_bundle is None:
        catalog_bundle = get_catalog_bundle()

    products = (
        catalog_bundle
        .get("neural_dsp", {})
        .get("products", [])
    )

    products = merge_nolly_x_product(products)

    lookup = {}

    for product in products:
        canonical_name = product.get("name", "")

        if not canonical_name:
            continue

        aliases = (
            [canonical_name]
            + product.get("aliases", [])
        )

        for name in aliases:
            normalized = normalize_product_name(name)

            if normalized:
                lookup[normalized] = product

    for alias in (
        "Nolly",
        "Archetype Nolly",
        "Archetype: Nolly",
        "Archetype Nolly X",
        "Archetype: Nolly X",
    ):
        lookup[
            normalize_product_name(alias)
        ] = NOLLY_X_PRODUCT

    return products, lookup


def canonical_neural_product(value, lookup):
    normalized = normalize_product_name(value)

    return (
        lookup.get(normalized)
        if normalized
        else None
    )


def validate_neural_recommendations(
    neural_dsp,
    catalog_bundle,
):
    if not isinstance(neural_dsp, dict):
        neural_dsp = {}

    products, lookup = get_verified_neural_products(
        catalog_bundle
    )

    warnings = []

    limitations = neural_dsp.get(
        "limitations",
        [],
    )

    if not isinstance(limitations, list):
        limitations = [limitations]

    limitations = [
        clean_text(item, 500)
        for item in limitations
        if isinstance(item, (str, int, float))
    ]

    recommendations = neural_dsp.get(
        "recommendations",
        [],
    )

    if not isinstance(recommendations, list):
        recommendations = []

    recommended = str(
        neural_dsp.get("recommended_plugin", "")
        or ""
    ).strip()

    if not recommended and recommendations:
        first = recommendations[0]

        if isinstance(first, dict):
            recommended = str(
                first.get("name")
                or first.get("plugin")
                or first.get("product")
                or ""
            ).strip()

        elif isinstance(first, (str, int, float)):
            recommended = str(first).strip()

    matched = canonical_neural_product(
        recommended,
        lookup,
    )

    if matched:
        canonical_name = matched["name"]

        neural_dsp["recommended_plugin"] = (
            canonical_name
        )

        if normalize_product_name(
            recommended
        ) != normalize_product_name(
            canonical_name
        ):
            limitations.append(
                f"Legacy or alternate product name "
                f"'{recommended}' was normalized to "
                f"'{canonical_name}'."
            )

    else:
        if (
            recommended
            and recommended.upper() != "UNKNOWN"
        ):
            limitations.append(
                f"The AI suggested '{recommended}', but "
                "that name could not be matched to a "
                "Neural DSP catalog product. It has not "
                "been accepted as a verified product."
            )

        neural_dsp["recommended_plugin"] = (
            "UNKNOWN (not in Neural DSP catalog)"
        )

        warnings.append(
            "The AI's Neural DSP recommendation did not "
            "match a catalog product."
        )

    alternatives = neural_dsp.get(
        "alternatives",
        [],
    )

    if not isinstance(alternatives, list):
        alternatives = []

    for recommendation in recommendations[1:]:
        if isinstance(recommendation, dict):
            alternatives.append(
                recommendation.get("name")
                or recommendation.get("plugin")
                or recommendation.get("product")
                or ""
            )

        elif isinstance(recommendation, (str, int, float)):
            alternatives.append(str(recommendation))

    verified_alternatives = []
    rejected_alternatives = []

    for alternative in alternatives:
        if isinstance(alternative, dict):
            candidate_name = (
                alternative.get("name")
                or alternative.get("plugin")
                or alternative.get("product")
                or ""
            )

        elif isinstance(alternative, (str, int, float)):
            candidate_name = str(alternative)

        else:
            continue

        candidate_name = str(
            candidate_name
        ).strip()

        match = canonical_neural_product(
            candidate_name,
            lookup,
        )

        if match:
            canonical_name = match["name"]

            if (
                canonical_name
                != neural_dsp["recommended_plugin"]
                and canonical_name
                not in verified_alternatives
            ):
                verified_alternatives.append(
                    canonical_name
                )

        elif candidate_name:
            rejected_alternatives.append(
                candidate_name
            )

    if rejected_alternatives:
        limitations.append(
            "Unverified Neural DSP alternatives were removed: "
            + ", ".join(rejected_alternatives[:10])
        )

        warnings.append(
            "One or more AI-generated Neural DSP alternatives "
            "were not found in the catalog and were removed."
        )

    neural_dsp["alternatives"] = verified_alternatives

    neural_dsp["limitations"] = list(
        dict.fromkeys(limitations)
    )

    neural_dsp["catalog_validation"] = {
        "status": "validated",
        "catalog_product_count": len(products),
        "recommended_plugin_verified": bool(matched),
        "recommended_plugin_catalog_status": (
            matched.get("catalog_status")
            if matched else None
        ),
        "recommended_plugin_status_code": (
            matched.get("catalog_status_code")
            if matched else None
        ),
        "alternatives_verified": len(
            verified_alternatives
        ),
        "catalog_source": NEURAL_CATALOG_URL,
    }

    return neural_dsp, warnings


# ============================================================
# DDGS RESEARCH SEARCH
# ============================================================

def source_relevance(
    item,
    artist,
    album,
    song,
    query,
):
    title = clean_text(
        item.get("title", "")
    ).lower()

    snippet = clean_text(
        item.get("body", "")
    ).lower()

    url = str(
        item.get("href", "")
    ).lower()

    combined = f"{title} {snippet} {url}"
    query_lower = query.lower()

    score = 0

    artist_words = [
        word.lower()
        for word in re.findall(
            r"\b[\w'-]+\b",
            artist,
        )
        if len(word) > 2
    ]

    album_words = [
        word.lower()
        for word in re.findall(
            r"\b[\w'-]+\b",
            album,
        )
        if len(word) > 2
    ]

    song_words = [
        word.lower()
        for word in re.findall(
            r"\b[\w'-]+\b",
            song,
        )
        if len(word) > 2
    ]

    artist_match = any(
        word in combined
        for word in artist_words
    )

    if artist_match:
        score += 5

    if album_words and any(
        word in combined
        for word in album_words
    ):
        score += 4

    if song_words and any(
        word in combined
        for word in song_words
    ):
        score += 4

    gear_matches = sum(
        1 for term in RELEVANCE_TERMS
        if term in combined
    )

    score += min(gear_matches, 5)

    if "neural dsp official" in query_lower:
        if "neural" in combined or "plugin" in combined:
            score += 3

    if "tone3000" in query_lower:
        if "tone3000" in combined or "nam" in combined:
            score += 3

    if "site:" in query_lower and artist_match:
        score += 2

    if not artist_match:
        if (
            album_words
            and any(word in combined for word in album_words)
        ):
            score += 1

        elif (
            song_words
            and any(word in combined for word in song_words)
        ):
            score += 1

    return score


def build_search_queries(artist, album, song):
    searches = []

    if album:
        searches.extend([
            f'"{artist}" "{album}" guitar gear recording',
            f'"{artist}" "{album}" guitar amps pedals interview',
            f'"{artist}" "{album}" recording studio engineer',
            f'"{artist}" "{album}" guitar cabinet speakers microphones',
        ])

    if song:
        searches.extend([
            f'"{artist}" "{song}" guitar tone',
            f'"{artist}" "{song}" guitar equipment recording',
            f'"{artist}" "{song}" guitar tuning amp recording',
        ])

    searches.extend([
        f'"{artist}" guitarist rig rundown guitar amps pedals',
        f'"{artist}" guitar equipment interview',
        f'"{artist}" guitar recording studio engineer',
        f'"{artist}" guitar amplifier cabinet speaker recording',
        f'site:tone3000.com {artist} guitar NAM',
        f'site:tone3000.com {artist} guitar amp capture',
        f'{artist} guitar cabinet IR recording gear',
        'Neural DSP official plugin amp models controls manual',
    ])

    return list(dict.fromkeys(searches))


def search_web(artist, album, song):
    searches = build_search_queries(
        artist,
        album,
        song,
    )

    diagnostics = {
        "provider": "DDGS",
        "status": "running",
        "queries_total": len(searches),
        "queries_attempted": 0,
        "raw_results": 0,
        "valid_urls": 0,
        "accepted_results": 0,
        "backends_attempted": [],
        "backend_results": {},
        "errors": [],
    }

    candidates = []
    seen = set()

    backend_attempts = [
        "auto",
        "bing",
        "google",
        "brave",
    ]

    for backend in backend_attempts:
        if len(candidates) >= MAX_SOURCES:
            break

        diagnostics["backends_attempted"].append(
            backend
        )

        backend_count = 0

        if backend == "auto":
            query_batch = searches[:8]

        elif backend in ("bing", "google"):
            query_batch = searches[:6]

        else:
            query_batch = searches[:5]

        try:
            with DDGS(timeout=15) as ddgs:

                for query in query_batch:
                    if len(candidates) >= MAX_SOURCES:
                        break

                    diagnostics["queries_attempted"] += 1

                    try:
                        found = ddgs.text(
                            query,
                            max_results=5,
                            backend=backend,
                        )

                        for item in found or []:
                            diagnostics["raw_results"] += 1
                            backend_count += 1

                            url = str(
                                item.get("href", "")
                            ).strip()

                            if not is_valid_source_url(url):
                                continue

                            diagnostics["valid_urls"] += 1

                            normalized_url = (
                                url.split("#")[0]
                                .rstrip("/")
                                .lower()
                            )

                            if normalized_url in seen:
                                continue

                            title = clean_text(
                                item.get("title", "")
                            )

                            snippet = clean_text(
                                item.get("body", "")
                            )

                            if not title:
                                continue

                            score = source_relevance(
                                item,
                                artist,
                                album,
                                song,
                                query,
                            )

                            combined = (
                                title + " " + snippet
                            ).lower()

                            artist_match = (
                                artist.lower() in combined
                            )

                            song_match = (
                                bool(song)
                                and song.lower() in combined
                            )

                            album_match = (
                                bool(album)
                                and album.lower() in combined
                            )

                            if score < 2 and not (
                                artist_match
                                or song_match
                                or album_match
                            ):
                                continue

                            seen.add(normalized_url)

                            candidates.append({
                                "title": title,
                                "url": url,
                                "snippet": snippet,
                                "search_query": query,
                                "relevance_score": score,
                                "domain": get_domain(url),
                                "backend": backend,
                            })

                    except Exception as error:
                        diagnostics["errors"].append({
                            "backend": backend,
                            "query": query,
                            "error": str(error)[:200],
                        })

        except Exception as error:
            diagnostics["errors"].append({
                "backend": backend,
                "error": str(error)[:250],
            })

        diagnostics["backend_results"][backend] = (
            backend_count
        )

        if (
            backend == "auto"
            and len(candidates) >= MAX_SOURCES
        ):
            break

    candidates.sort(
        key=lambda item: item["relevance_score"],
        reverse=True,
    )

    selected = candidates[:MAX_SOURCES]

    results = []

    for index, item in enumerate(
        selected,
        start=1,
    ):
        results.append({
            "source_id": f"S{index}",
            "title": item["title"],
            "url": item["url"],
            "snippet": item["snippet"],
            "search_query": item["search_query"],
            "relevance_score": item["relevance_score"],
            "domain": item["domain"],
            "search_backend": item["backend"],
            "page_status": "Not fetched",
            "page_title": "",
            "page_text": "",
        })

    diagnostics["accepted_results"] = len(results)

    if results:
        diagnostics["status"] = "success"

    elif diagnostics["raw_results"] > 0:
        diagnostics["status"] = "results_filtered"

    elif diagnostics["errors"]:
        diagnostics["status"] = "search_errors"

    else:
        diagnostics["status"] = "no_results"

    return results, diagnostics


def research_source_pages(results):
    fetched_count = 0

    ranked = sorted(
        results,
        key=lambda item: item.get(
            "relevance_score",
            0,
        ),
        reverse=True,
    )

    for item in ranked[:MAX_PAGE_FETCHES]:
        page, error = fetch_page_text(
            item.get("url", "")
        )

        if page:
            item["page_status"] = "Full page extracted"
            item["page_title"] = page["page_title"]
            item["page_text"] = page["page_text"]

            fetched_count += 1

        else:
            item["page_status"] = (
                error or "Fetch failed"
            )

            item["page_title"] = ""
            item["page_text"] = ""

    for item in results:
        if item["page_status"] == "Not fetched":
            item["page_status"] = (
                "Not selected for full-page extraction"
            )

    return fetched_count


# ============================================================
# AI PROMPT
# ============================================================

def build_catalog_prompt_context(bundle):
    lines = []

    neural = bundle.get(
        "neural_dsp",
        {},
    )

    neural_products = neural.get(
        "products",
        [],
    )

    lines.append(
        "NEURAL DSP CATALOG PRODUCTS:"
    )

    for product in neural_products:
        name = product.get("name", "")

        if not name:
            continue

        status = product.get(
            "catalog_status",
            "Catalog status unavailable",
        )

        lines.append(
            f"- {name} | Catalog status: {status}"
        )

    lines.append(
        "\nNEURAL DSP CATALOG STATUS:"
    )

    lines.append(
        str(neural.get("status", "Unknown"))
    )

    amplitube = bundle.get(
        "amplitube",
        {},
    )

    items = amplitube.get(
        "items",
        [],
    )

    lines.append(
        "\nAMPLITUBE 5 MAX INVENTORY:"
    )

    lines.append(
        "Inventory status: "
        + str(amplitube.get("status", "Unknown"))
    )

    lines.append(
        "Official advertised total: "
        + str(
            amplitube.get(
                "official_advertised_total",
                AMPLITUBE_EXPECTED_TOTAL,
            )
        )
    )

    lines.append(
        "Extracted inventory total: "
        + str(
            amplitube.get(
                "extracted_total",
                0,
            )
        )
    )

    categories = [
        "AMP",
        "CAB",
        "STOMP",
        "RACK",
        "SPEAKER",
        "MIC",
        "ROOM",
    ]

    for category in categories:
        names = sorted({
            item.get("name", "")
            for item in items
            if (
                item.get("category", "").upper()
                == category
                and item.get("name")
            )
        })

        if names:
            lines.append(
                f"\n{category}:"
            )

            lines.extend(
                f"- {name}"
                for name in names
            )

    lines.append(
        "\nUse exact inventory names when recommending "
        "software gear. Do not invent plugin controls, "
        "historical gear claims, or software products. "
        "Distinguish verified historical equipment from "
        "modern recreation suggestions."
    )

    lines.append(
        "A catalog fallback is not the same as a live "
        "catalog listing. Do not describe fallback products "
        "as freshly scraped listings."
    )

    return "\n".join(lines)


def build_prompt(
    artist,
    album,
    song,
    results,
    catalog_context="",
):
    subject = " ".join(
        part
        for part in [artist, album, song]
        if part
    )

    source_sections = []

    for item in results:
        source_id = (
            item.get("source_id")
            or item.get("id", "")
        )

        title = item.get(
            "title",
            "Untitled",
        )

        domain = item.get("domain", "")
        url = item.get("url", "")

        query = (
            item.get("search_query")
            or item.get("query", "")
        )

        status = item.get(
            "page_status",
            "not fetched",
        )

        snippet = item.get("snippet", "")
        page_text = item.get("page_text", "")

        section = [
            f"[{source_id}]",
            f"Title: {title}",
            f"Domain: {domain}",
            f"URL: {url}",
            f"Search query: {query}",
            f"Page status: {status}",
            f"Snippet: {snippet}",
        ]

        if page_text:
            section.append(
                f"Extracted page text:\n{page_text}"
            )

        else:
            section.append(
                "Full page text unavailable. Use only "
                "the supplied search-result information "
                "and do not imply the page was fully reviewed."
            )

        source_sections.append(
            "\n".join(section)
        )

    source_text = "\n\n".join(
        source_sections
    )

    return f"""
You are ToneHunter AI, a rigorous guitar-tone research assistant.

RESEARCH SUBJECT:
{subject}

SOFTWARE CATALOG CONTEXT:
{catalog_context}

RESEARCH SOURCES:
{source_text}

Research the guitar tones associated with this recording.

IMPORTANT EVIDENCE RULES:

1. Never invent historical equipment, interviews, recording
   techniques, product names, NAM profiles, IRs, URLs, or citations.

2. Clearly distinguish:
   REPORTED: A source explicitly reports the information.
   VERIFIED: Supported by strong, direct evidence.
   INFERRED: A technically reasonable conclusion, not confirmed fact.
   UNKNOWN: Reliable evidence was not found.

3. Cite supplied research sources using their exact IDs, such as [S1].
   Never invent source IDs.

4. Do not treat a search snippet as a fully reviewed article.

5. If sources disagree, explain the disagreement.

6. Separate historically documented equipment from modern
   recreation recommendations.

7. Do not claim that a particular guitar, pickup, amp, pedal,
   cabinet, microphone, or recording technique was used unless
   the supplied evidence supports that claim.

8. If the exact recording setup cannot be verified, say so.

9. Use the supplied software catalog. Do not invent AmpliTube
   MAX inventory names or Neural DSP products.

10. Prefer current Neural DSP X versions when available.
    If a legacy Nolly name is mentioned, resolve it to
    Archetype: Nolly X when appropriate.

11. Do not fabricate Tone3000 NAM profiles or cabinet IR links.
    If an exact match cannot be verified, describe useful
    search terms and suitable alternatives instead.

12. Do not invent software controls or parameter names.

WRITE THE REPORT USING THESE EIGHT SECTIONS:

# 1. TONE OVERVIEW
Describe gain, saturation, low-end response, midrange, high
frequencies, pick attack, dynamics, sustain, compression,
stereo image, layering, and production character.

Label observations as inferred when not directly supported.

# 2. HISTORICAL GEAR

Investigate guitars, pickups, tunings, strings, amplifiers, preamps, power amps, cabinets, speakers, pedals, effects, microphones, recording equipment, studio techniques, and mixing techniques.

RESEARCH REQUIREMENTS:

1. Search specifically for guitarist interviews, producer interviews, studio interviews, rig rundowns, equipment lists, live rig details, recording sessions, album production notes, and manufacturer artist profiles.

2. Search using the artist name, album title, individual song title, guitarist names, and combinations of specific gear categories.

3. Prioritize original interviews, firsthand statements, studio documentation, and credible equipment records over generic gear articles.

4. Distinguish between equipment used during live performances and equipment used to record the specific album or song.

5. Never assume that equipment used on tour was used in the studio.

6. For every gear item, classify the evidence as:
   
   - VERIFIED: Direct, reliable evidence.
   - REPORTED: Credible secondary reporting.
   - INFERRED: Reasonable tonal or technical deduction, not confirmed.
   - UNKNOWN: No reliable evidence found.

7. Include the source title, URL, relevant evidence, and confidence classification for every reported or verified item.

8. Do not invent guitar models, pickups, amplifiers, cabinets, speakers, pedals, microphones, or recording equipment.

9. Do not mark an item UNKNOWN until relevant targeted searches have been attempted.

10. If sources disagree, explain the disagreement instead of choosing one without evidence.

11. Keep historical equipment separate from modern recreation recommendations.
# 3. EVIDENCE & CONFIDENCE
Explain which findings have strong evidence and which are
uncertain. Identify direct artist or engineer statements,
interviews, studio documentation, secondary reporting,
inferences, and missing information.

# 4. RECOMMENDED SIGNAL CHAIN
Provide two separate chains.

A. Historically grounded chain:
Only include equipment supported by evidence. Mark unknown
elements rather than filling gaps with guesses.

B. Modern recreation chain:
Recommend practical modern equipment and plugins that can
approximate the sound. Explain the purpose of each stage.

Include gain staging and useful starting-point guidance.

# 5. AMP SIM & NAM MATCHES
Recommend appropriate Neural DSP products from the supplied
catalog only. Discuss useful NAM profile search targets.

Explain why each recommendation fits, what it reproduces,
what it cannot reproduce, and whether it is verified or inferred.

Never invent a specific NAM profile.

# 6. CABINET IR MATCHES
Describe suitable cabinet and speaker characteristics.
Recommend IR search terms based on cabinet type, speaker type,
microphone, microphone position, and recording character.

Only identify a specific IR as available if supplied research
actually verifies it.

# 7. REAPER SETUP
Provide a practical track and bus arrangement, including
guitar tracks, double tracking, panning, quad tracking where
appropriate, amp simulation, IR placement, EQ, filtering,
compression, effects sends, guitar bus, and master bus.

Give useful starting points, not falsely precise settings.

# 8. FINAL TONE RECIPE
Provide a concise practical recipe with guitar and pickup,
tuning, playing technique, amp/plugin choice, gain and EQ,
cabinet and IR direction, track layering, and Reaper processing.

Separate confirmed facts from recreation choices.

End with source notes explaining which sources were most
useful and what information remains unverified.

OUTPUT FORMAT:

Return valid JSON only. Do not use Markdown fences.

Use exactly this general structure:

{{
  "analysis": "Complete report using the eight numbered sections.",
  "sources_used": [
    {{
      "id": "S1",
      "title": "Source title",
      "url": "https://example.com",
      "relevance": "What this source supports."
    }}
  ],
  "neural_dsp": {{
    "recommended_plugin": "Exact catalog product name or UNKNOWN",
    "alternatives": [],
    "limitations": []
  }},
  "signal_chain": {{
    "historical": [],
    "modern_recreation": []
  }}
}}

If evidence is insufficient, provide a useful report that
clearly identifies the unknowns instead of guessing.

The JSON must be syntactically valid.
"""


# ============================================================
# REPORT VALIDATION
# ============================================================

def validate_report(
    data,
    results,
    model_name,
    catalog_bundle=None,
):
    warnings = []

    if not isinstance(data, dict):
        raise ValueError(
            "AI response was not a JSON object."
        )

    analysis = data.get(
        "analysis",
        "",
    )

    if (
        not isinstance(analysis, str)
        or not analysis.strip()
    ):
        raise ValueError(
            "AI response did not contain a valid analysis."
        )

    trusted_sources = {
        item.get("source_id") or item.get("id"): item
        for item in results
        if item.get("source_id") or item.get("id")
    }

    valid_ids = set(
        trusted_sources
    )

    def replace_invalid_citations(match):
        citation_id = match.group(1)

        if citation_id not in valid_ids:
            warnings.append(
                f"Unsupported citation removed: {citation_id}"
            )

            return "[UNSUPPORTED CITATION]"

        return match.group(0)

    analysis = re.sub(
        r"\[(S\d+)\]",
        replace_invalid_citations,
        analysis,
    )

    ai_sources = data.get(
        "sources_used",
        [],
    )

    if not isinstance(ai_sources, list):
        ai_sources = []

        warnings.append(
            "Invalid sources_used structure."
        )

    validated_sources = []
    seen_source_ids = set()

    for source in ai_sources:
        if not isinstance(source, dict):
            continue

        source_id = str(
            source.get("id", "")
        )

        if source_id not in trusted_sources:
            warnings.append(
                f"Unsupported source reference omitted: {source_id}"
            )

            continue

        if source_id in seen_source_ids:
            continue

        seen_source_ids.add(source_id)

        original = trusted_sources[source_id]

        validated_sources.append({
            "id": source_id,
            "title": original.get("title", ""),
            "url": original.get("url", ""),
            "relevance": clean_text(
                source.get("relevance", ""),
                500,
            ),
        })

    neural_dsp = data.get(
        "neural_dsp",
        {},
    )

    if not isinstance(neural_dsp, dict):
        neural_dsp = {}

        warnings.append(
            "Invalid Neural DSP recommendation structure."
        )

    neural_dsp, neural_warnings = (
        validate_neural_recommendations(
            neural_dsp,
            catalog_bundle,
        )
    )

    warnings.extend(
        neural_warnings
    )

    signal_chain = data.get(
        "signal_chain",
        {},
    )

    if not isinstance(signal_chain, dict):
        signal_chain = {}

        warnings.append(
            "Invalid signal_chain structure."
        )

    def clean_chain(value, label):
        if not isinstance(value, list):
            warnings.append(
                f"Invalid {label} signal chain; "
                "replaced with an empty list."
            )

            return []

        cleaned = []

        for entry in value[:30]:
            if isinstance(entry, str):
                text = clean_text(
                    entry,
                    500,
                )

                if text:
                    cleaned.append(text)

            elif isinstance(entry, dict):
                safe_entry = {}

                for key, item in list(entry.items())[:15]:
                    if isinstance(
                        item,
                        (str, int, float, bool),
                    ):
                        safe_entry[
                            clean_text(key, 80)
                        ] = clean_text(
                            item,
                            500,
                        )

                if safe_entry:
                    cleaned.append(safe_entry)

        return cleaned

    signal_chain = {
        "historical": clean_chain(
            signal_chain.get(
                "historical",
                [],
            ),
            "historical",
        ),
        "modern_recreation": clean_chain(
            signal_chain.get(
                "modern_recreation",
                [],
            ),
            "modern_recreation",
        ),
    }

    fetched = sum(
        1 for item in results
        if (
            "extracted"
            in item.get("page_status", "").lower()
            or "fetched"
            in item.get("page_status", "").lower()
        )
    )

    failed = sum(
        1 for item in results
        if (
            item.get(
                "page_status",
                "",
            ).upper().startswith("HTTP")
            or "failed"
            in item.get("page_status", "").lower()
            or "could not be reached"
            in item.get("page_status", "").lower()
        )
    )

    if not results:
        warnings.append(
            "No usable web search sources were available."
        )

    if fetched == 0 and results:
        warnings.append(
            "No full source pages were successfully extracted. "
            "The report may rely on search-result snippets."
        )

    if failed:
        warnings.append(
            f"{failed} source page(s) could not be extracted."
        )

    return {
        "analysis": analysis,
        "neural_dsp": neural_dsp,
        "signal_chain": signal_chain,
        "sources_used": validated_sources,
        "model_used": model_name,
        "warnings": warnings,
    }


def parse_report(
    raw,
    results,
    model_name,
    catalog_bundle=None,
):
    if not isinstance(raw, str):
        raise ValueError(
            "AI returned an empty or invalid response."
        )

    cleaned = raw.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned,
        )

    try:
        data = json.loads(cleaned)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"AI returned invalid JSON: {exc}"
        ) from exc

    return validate_report(
        data,
        results,
        model_name,
        catalog_bundle,
    )


# ============================================================
# GEMINI AI
# ============================================================

def analyze_with_gemini(
    prompt,
    results,
    catalog_bundle=None,
):
    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    from google import genai
    from google.genai import types

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.8-flash",
    )

    client = genai.Client(
        api_key=api_key,
        http_options={
            "timeout": 120000,
        },
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
            max_output_tokens=12000,
        ),
    )

    if not response or not response.text:
        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return parse_report(
        response.text,
        results,
        model_name,
        catalog_bundle,
    )


# ============================================================
# GROQ BACKUP AI
# ============================================================

def analyze_with_groq(
    prompt,
    results,
    catalog_bundle=None,
):
    api_key = os.getenv(
        "GROQ_API_KEY"
    )

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured."
        )

    model_name = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b",
    )

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are ToneHunter AI. Follow the supplied "
                    "research instructions and return valid JSON only."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0.2,
        "max_completion_tokens": 12000,
        "response_format": {
            "type": "json_object",
        },
    }

    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "ToneHunter-AI/0.16",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=120,
        ) as response:

            response_data = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as exc:
        body = exc.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Groq HTTP {exc.code}: {body[:1500]}"
        ) from exc

    choices = response_data.get(
        "choices",
        [],
    )

    if not choices:
        raise RuntimeError(
            "Groq returned no completion choices."
        )

    raw = (
        choices[0]
        .get("message", {})
        .get("content", "")
    )

    return parse_report(
        raw,
        results,
        model_name,
        catalog_bundle,
    )


# ============================================================
# AI PROVIDER FALLBACK
# ============================================================

def analyze_with_ai(
    prompt,
    results,
    catalog_bundle=None,
):
    errors = []

    try:
        return analyze_with_gemini(
            prompt,
            results,
            catalog_bundle,
        )

    except Exception as exc:
        errors.append(
            f"Gemini: {exc}"
        )

    try:
        report = analyze_with_groq(
            prompt,
            results,
            catalog_bundle,
        )

        report["warnings"].append(
            "Gemini was unavailable. Groq backup was used."
        )

        return report

    except Exception as exc:
        errors.append(
            f"Groq: {exc}"
        )

    raise RuntimeError(
        "All AI providers failed. "
        + " | ".join(errors)
    )


# ============================================================
# RESEARCH ENGINE
# ============================================================

def run_research(artist, album, song):
    subject = " ".join(
        part
        for part in [artist, album, song]
        if part
    )

    results, search_diagnostics = search_web(
        artist,
        album,
        song,
    )

    fetched_count = research_source_pages(
        results
    )

    try:
        catalog_bundle = get_catalog_bundle()

    except Exception as exc:
        catalog_bundle = {
            "catalog_version": VERSION,
            "neural_dsp": {
                "products": [
                    dict(NOLLY_X_PRODUCT)
                ],
                "status": (
                    "Catalog fallback used"
                ),
            },
            "amplitube": {
                "items": [],
                "status": (
                    "Catalog unavailable"
                ),
            },
        }

        catalog_error = str(exc)

    else:
        catalog_error = None

    catalog_context = build_catalog_prompt_context(
        catalog_bundle
    )

    prompt = build_prompt(
        artist,
        album,
        song,
        results,
        catalog_context,
    )

    try:
        report = analyze_with_ai(
            prompt,
            results,
            catalog_bundle,
        )

    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "app": "ToneHunter AI",
                "version": VERSION,
                "subject": subject,
                "result_count": len(results),
                "pages_fetched": fetched_count,
                "error": str(exc),
                "search_diagnostics": search_diagnostics,
                "results": results,
            },
        )

    warnings = report.get(
        "warnings",
        [],
    )

    if catalog_error:
        warnings.append(
            f"Catalog fallback was used: {catalog_error}"
        )

    catalog_validation = {
        "neural_dsp_products": len(
            catalog_bundle.get(
                "neural_dsp",
                {},
            ).get(
                "products",
                [],
            )
        ),
        "neural_dsp_live_products": (
            catalog_bundle.get(
                "neural_dsp",
                {},
            ).get(
                "live_catalog_count",
                0,
            )
        ),
        "neural_dsp_inferred_products": (
            catalog_bundle.get(
                "neural_dsp",
                {},
            ).get(
                "slug_inferred_count",
                0,
            )
        ),
        "amplitube_items": len(
            catalog_bundle.get(
                "amplitube",
                {},
            ).get(
                "items",
                [],
            )
        ),
        "amplitube_complete_match": (
            catalog_bundle.get(
                "amplitube",
                {},
            ).get(
                "complete_match",
                False,
            )
        ),
    }

    evidence_note = (
        "Historical gear claims are limited to the supplied "
        "research evidence. Inferences and unknowns are identified "
        "in the report."
    )

    catalog_note = (
        "Software recommendations are checked against the available "
        "catalog. Catalog availability does not establish historical use."
    )

    return {
        "ok": True,
        "app": "ToneHunter AI",
        "version": VERSION,
        "subject": subject,
        "result_count": len(results),
        "pages_fetched": fetched_count,
        "analysis": report["analysis"],
        "neural_dsp": report["neural_dsp"],
        "signal_chain": report["signal_chain"],
        "sources_used": report["sources_used"],
        "model_used": report["model_used"],
        "evidence_note": evidence_note,
        "catalog_note": catalog_note,
        "catalog_validation": catalog_validation,
        "search_diagnostics": search_diagnostics,
        "results": results,
        "warnings": warnings,
    }


# ============================================================
# RESEARCH ENDPOINT
# ============================================================

@app.get("/api/research")
def research(
    request: Request,
    artist: str = Query(
        ...,
        min_length=1,
        max_length=120,
    ),
    album: str = Query(
        "",
        max_length=120,
    ),
    song: str = Query(
        "",
        max_length=120,
    ),
):
    check_rate_limit(request)

    artist = artist.strip()
    album = album.strip()
    song = song.strip()

    if not artist:
        raise HTTPException(
            status_code=400,
            detail="Artist is required.",
        )

    if not _research_semaphore.acquire(
        blocking=False
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "Research is busy. Please try again shortly."
            ),
        )

    try:
        return run_research(
            artist,
            album,
            song,
        )

    finally:
        _research_semaphore.release()


# ============================================================
# POST RESEARCH ENDPOINT
# ============================================================

@app.post("/api/research")
async def research_post(request: Request):
    check_rate_limit(request)

    content_length = request.headers.get(
        "content-length"
    )

    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BODY:
                raise HTTPException(
                    status_code=413,
                    detail="Request body is too large.",
                )

        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid Content-Length header.",
            )

    body = await request.body()

    if len(body) > MAX_REQUEST_BODY:
        raise HTTPException(
            status_code=413,
            detail="Request body is too large.",
        )

    try:
        payload = json.loads(
            body.decode("utf-8")
        )

    except Exception:
        raise HTTPException(
            status_code=400,
            detail=(
                "Request body must contain valid JSON."
            ),
        )

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400,
            detail=(
                "Request body must be a JSON object."
            ),
        )

    artist = str(
        payload.get("artist", "")
    ).strip()

    album = str(
        payload.get("album", "")
    ).strip()

    song = str(
        payload.get("song", "")
    ).strip()

    if not artist:
        raise HTTPException(
            status_code=400,
            detail="Artist is required.",
        )

    if (
        len(artist) > 120
        or len(album) > 120
        or len(song) > 120
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Artist, album, and song fields must be "
                "120 characters or less."
            ),
        )

    if not _research_semaphore.acquire(
        blocking=False
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "Research is busy. Please try again shortly."
            ),
        )

    try:
        return run_research(
            artist,
            album,
            song,
        )

    finally:
        _research_semaphore.release()
