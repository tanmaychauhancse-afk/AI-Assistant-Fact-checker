import re
import time
import logging
import json
import os
from functools import partial
from pathlib import Path
from typing import Callable, List, Dict, Any, Optional
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from dotenv import load_dotenv
from ddgs import DDGS

from src.nlp_rules import extract_claim, generate_query, verify_claim
from src.LLM_NLP import get_llm, get_nlp

load_dotenv()
logger = logging.getLogger(__name__)

CACHE_FILE = Path(os.getenv("SEARCH_CACHE_FILE", ".cache/search_cache.json"))
SEARCH_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", 5))
SEARCH_MAX_SNIPPETS = int(os.getenv("SEARCH_MAX_SNIPPETS", 3))
SEARCH_TIMEOUT_SEC = int(os.getenv("SEARCH_TIMEOUT_SEC", 6))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.40))

CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
_cache_lock = Lock()
_MEMORY_CACHE: Optional[Dict[str, list]] = None
_EXECUTOR = ThreadPoolExecutor(max_workers=4)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CITATION_RE = re.compile(r"\[\s*(?:\d+|[a-zA-Z])\s*\]")
_DATE_PREFIX_RE = re.compile(
    r"^(?:[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|"
    r"\d+\s+(?:hour|day|week|month|year)s?\s+ago)\s*[·•|\-–—]+\s*"
)
_WHITESPACE_RE = re.compile(r"\s+")

HIGH_CREDIBILITY_DOMAINS = {
    "snopes.com", "factcheck.org", "politifact.com", "altnews.in", "boomlive.in",
    "reuters.com", "apnews.com", "bbc.com", "npr.org", "theguardian.com",
    "nytimes.com", "washingtonpost.com", "cnn.com", "bloomberg.com",
}

BLOCK_DOMAINS = {
    "youtube.com", "x.com", "facebook.com", "instagram.com",
    "tiktok.com", "reddit.com", "pinterest.com", "twitter.com",
}


def start_up():
    get_llm()
    get_nlp()


def load_cache() -> Dict[str, list]:
    global _MEMORY_CACHE
    if _MEMORY_CACHE is None:
        if CACHE_FILE.exists():
            try:
                _MEMORY_CACHE = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"Failed to read search cache: {e}")
                _MEMORY_CACHE = {}
        else:
            _MEMORY_CACHE = {}
    return _MEMORY_CACHE


def get_cached_evidence(query: str) -> Optional[list]:
    with _cache_lock:
        return load_cache().get(query)


def save_to_cache(query: str, evidence_list: list) -> None:
    with _cache_lock:
        cache = load_cache()
        cache[query] = evidence_list
        try:
            CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to write search cache: {e}")


def extract_domain(url: str) -> str:
    if not url or not isinstance(url, str):
        return ""
    try:
        netloc = urlparse(url=url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception as e:
        logger.warning(f"Failed to parse URL '{url}': {e}")
        return ""


def score_source(domain: str) -> int:
    if not domain or domain in BLOCK_DOMAINS:
        return -1
    if any(domain == hc or domain.endswith("." + hc) for hc in HIGH_CREDIBILITY_DOMAINS):
        return 3
    if domain.endswith(".gov") or domain.endswith(".edu") or domain.endswith(".org"):
        return 2
    return 1


def clean_snippet(text: str) -> str:
    text = _HTML_TAG_RE.sub("", text)
    text = _CITATION_RE.sub("", text)
    text = _DATE_PREFIX_RE.sub("", text.strip())
    return _WHITESPACE_RE.sub(" ", text).strip()


def fetch_and_filter_evidence(
    claim_request: str,
    query: str,
    max_snippets: int = SEARCH_MAX_SNIPPETS,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    retries: int = 2,
) -> List[Dict[str, Any]]:
    if not claim_request or not claim_request.strip():
        raise ValueError("Original claim_request is required in fetch_and_filter_evidence.")

    raw_results = []
    for attempt in range(1, retries + 1):
        try:
            with DDGS(timeout=SEARCH_TIMEOUT_SEC) as ddgs:
                result = list(ddgs.text(query, max_results=SEARCH_MAX_RESULTS))
                if result:
                    for item in result:
                        raw_results.append({
                            "title": clean_snippet(item.get("title", "")),
                            "url": item.get("href", ""),
                            "snippet": clean_snippet(item.get("body", "")),
                        })
                    break
        except Exception as e:
            logger.warning(f"Search attempt {attempt}/{retries} failed for query '{query}': {e}")
            if attempt < retries:
                time.sleep(0.8 * attempt)
            else:
                logger.error(f"All search attempts exhausted for query: {query}")
                return []

    if not raw_results:
        logger.info(f"No web search results returned for query: '{query}'")
        return []

    scored_results = []
    seen_domains = set()

    for item in raw_results:
        domain = extract_domain(item["url"])
        score = score_source(domain)
        snippet_text = item["snippet"]

        if score < 0 or domain in seen_domains or not snippet_text:
            continue

        seen_domains.add(domain)
        trimmed_snippet = snippet_text[:350] + "..." if len(snippet_text) > 350 else snippet_text
        scored_results.append({
            "title": item["title"],
            "url": item["url"],
            "domain": domain,
            "snippet": trimmed_snippet,
            "score": score,
        })

    if not scored_results:
        return []

    nlp = get_nlp()
    claim_doc = nlp.make_doc(claim_request.strip())
    snippet_docs = nlp.pipe((item["snippet"] for item in scored_results), disable=nlp.pipe_names)

    relevant_evidence = []
    for item, snippet_doc in zip(scored_results, snippet_docs):
        similarity = (
            max(0.0, float(claim_doc.similarity(snippet_doc)))
            if (claim_doc.vector_norm and snippet_doc.vector_norm)
            else 0.0
        )
        if similarity >= similarity_threshold:
            item["similarity_score"] = round(similarity, 2)
            relevant_evidence.append(item)

    relevant_evidence.sort(key=lambda x: (x["score"], x["similarity_score"]), reverse=True)
    return relevant_evidence[:max_snippets]


def format_evidence_for_llm(evidence_list: List[Dict[str, Any]]) -> str:
    if not evidence_list:
        return "[STATUS: NO_EVIDENCE_FOUND - No verifiable web sources found.]"

    return "\n\n".join(
        f"source [{idx}] ({item.get('domain', 'Unknown')}):\n"
        f"Title: {item.get('title', 'Untitled Source')}\n"
        f"Snippet: {item.get('snippet', 'No snippet available.')}"
        for idx, item in enumerate(evidence_list, 1)
    )


def process_single_claim(
    claim_info: dict,
    on_token: Optional[Callable[[str], None]] = None,
) -> dict:
    claim_text = claim_info["claim_text"]

    t0 = time.time()
    search_query = generate_query(claim_text=claim_text)
    gen_duration = time.time() - t0

    t1 = time.time()
    evidence_list = get_cached_evidence(search_query)

    if evidence_list is not None:
        logger.info(f"[Cache Hit] Using cached search results for: '{search_query}'")
    else:
        evidence_list = fetch_and_filter_evidence(
            claim_request=claim_text,
            query=search_query,
            max_snippets=SEARCH_MAX_SNIPPETS,
        )
        save_to_cache(query=search_query, evidence_list=evidence_list)
    retrieval_time = time.time() - t1

    formatted_evidence = format_evidence_for_llm(evidence_list=evidence_list)

    t2 = time.time()
    verdict_data = verify_claim(
        claim=claim_text,
        evidence_context=formatted_evidence,
        evidence_sources=evidence_list,
        on_token=on_token,
    )
    verification_time = time.time() - t2

    return {
        "claim": claim_text,
        "has_motive": claim_info.get("has_motive", False),
        "motive_keywords": claim_info.get("motive_keywords", []),
        "search_query": search_query,
        "verdict": verdict_data["verdict"],
        "confidence": verdict_data["confidence"],
        "explanation": verdict_data["explanation"],
        "sources": [
            {
                "domain": e.get("domain", ""),
                "url": e.get("url", ""),
                "snippet": e.get("snippet", ""),
            }
            for e in evidence_list
        ],
        "times": {
            "search string": round(gen_duration, 3),
            "retrieval time": round(retrieval_time, 3),
            "verification_time": round(verification_time, 3),
        },
    }


def verify_comment_and_post(
    raw_text: str,
    on_token: Optional[Callable[[str], None]] = None,
    on_stage: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    pipeline_start = time.time()

    try:
        t_ext = time.time()
        extraction_res = extract_claim(raw_text, on_token=on_token)
        extraction_runtime = round(time.time() - t_ext, 3)

        if not extraction_res.get("is_checkworthy", False) or not extraction_res.get("enriched_claims", []):
            return {
                "input_text": raw_text,
                "is_checkworthy": False,
                "reasoning": extraction_res["reasoning"],
                "result": [],
                "total_latency_seconds": round(time.time() - pipeline_start, 2),
                "extraction_time_sec": extraction_runtime,
            }

        if on_stage:
            on_stage("Searching web & verifying evidence...")

        enriched_data = extraction_res["enriched_claims"]
        worker = partial(process_single_claim, on_token=on_token)
        if len(enriched_data) == 1:
            verification_result = [worker(enriched_data[0])]
        else:
            verification_result = list(_EXECUTOR.map(worker, enriched_data))

        return {
            "input_text": raw_text,
            "is_checkworthy": True,
            "reasoning": extraction_res.get("reasoning", ""),
            "result": verification_result,
            "total_latency_seconds": round(time.time() - pipeline_start, 2),
            "extraction_time_sec": extraction_runtime,
        }
    except Exception as e:
        logger.error(f"[Pipeline Error]: {e}")
        return {
            "input_text": raw_text,
            "is_checkworthy": False,
            "reasoning": f"Pipeline processing failed: {str(e)}",
            "result": [],
            "total_latency_seconds": round(time.time() - pipeline_start, 2),
            "extraction_time_sec": None,
        }