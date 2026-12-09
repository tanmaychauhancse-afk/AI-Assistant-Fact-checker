import re 
import time 
import logging 
from typing import List, Dict ,Any 
from ddgs import DDGS
from urllib.parse import urlparse
from src.LLM_NLP import get_nlp

nlp = get_nlp()

logger = logging.getLogger(__name__)

HIGH_CREDIBILITY_DOMAINS = {
    "snopes.com","factcheck.org","politifact.com","altnews.in","boomlive.in","reuters.com","apnews.com","bbc.com",
    "npr.org","theguardian.com","nytimes.com","washingtonpost.com","cnn.com","bloomberg.com"
}

BLOCK_DOMAINS = {
    "youtube.com","x.com","facebook.com","instagram.com","tiktok.com","reddit.com","pinterest.com","twitter.com"
}

def extract_domain(url:str) -> str:
    if not url or not isinstance(url,str): return ""
    try:
        netloc = urlparse(url=url).netloc.lower()
        return netloc[:4] if netloc.startswith("www.") else netloc
    except Exception as e:
        logger.warning(f"Failed to parse URL '{url}': {e}")
        return ""

def score_source(domain: str) -> int:
    if not domain or domain in BLOCK_DOMAINS: return -1 

    if any(hc_domain in domain for hc_domain in HIGH_CREDIBILITY_DOMAINS): return 3 

    if domain.endswith(".gov") or domain.endswith(".edu") or domain.endswith(".org"): return 2 

    return 1 

def clean_snippet(text: str) -> str: 
    text = re.sub(r"<[^>]+>","",text)
    text = re.sub(r"^(?:[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|\d+\s+(?:hour|day|week|month|year)s?\s+ago)\s*[·•|\-–—]+\s*",
        "",text.strip()
    )
    return re.sub(r"\s+"," ", text).strip()

def fetch_and_filter_evidence(claim_request: str ,query:str, max_snippets: int = 3,similarity_threshold : float =  0.40 , retries: int = 2) -> List[Dict[str, Any]]:
    raw_results = [] 
    for attempt in range(1, retries + 1):
        try:
            with DDGS(timeout= 6) as ddgs:
                result = list(ddgs.text(query,max_results = 5))
                if result:
                    for item in result:
                        raw_results.append({
                            "title": clean_snippet(item.get("title", "")),
                            "url": item.get("href", ""),
                            "snippet": clean_snippet(item.get("body", ""))
                        })
                    break

        except Exception as e:
            logger.warning(f"Search attempt {attempt}/{retries} failed for query '{query}':{e}")
            if attempt < retries : time.sleep(1.5 * attempt)
            else: 
                logging.error(f"All search entries exchauseted for query: {query}")
                return []
    if not raw_results:
        logger.info(f"No web search results returned for query: '{query}'")
        return [] 

    score_result = [] 
    seen_domain = set()  

    for item in raw_results:
        domain = extract_domain(item["url"])
        score = score_source(domain)

        if score < 0 or domain in seen_domain: continue

        seen_domain.add(domain)
        raw_snippet = item["snippet"]
        trimmed_snippet = raw_snippet[:350] + "..." if len(item["snippet"]) > 350 else raw_snippet
        score_result.append({
            "title": item["title"],
            "url": item["url"],
            "domain": domain,
            "snippet": trimmed_snippet,
            "score": score
        })

    score_result.sort(key=lambda x: x["score"], reverse= True)
    if not claim_request or not claim_request.strip(): 
        raise ValueError("Original claim_request is required in fetch evidence helper; search query cannot substitute for claim.")
    nlp = get_nlp()
    base_claim = claim_request.strip() 
    claim = nlp(base_claim)
    relevant_evidence = [] 
    for item in score_result:
        snippet_text = item.get("snippet", "").strip()
        if not snippet_text: continue 

        similarity = 0.0 
        snippet_doc = nlp.make_doc(snippet_text)
        if claim.vector_norm and snippet_doc.vector_norm:
            similarity = (
                max(0.0, float(claim.similarity(snippet_doc)))
            ) 
        if similarity >= similarity_threshold: 
            item["similarity_score"] = round(similarity, 2)
            relevant_evidence.append(item)

    relevant_evidence.sort(key=lambda x: (x["score"], x["similarity_score"]) , reverse=True)
    return relevant_evidence[:max_snippets]

def format_evidence_for_llm( evidence_list: List[Dict[str, Any]]) -> str:
    
    if not evidence_list : 
        return "[STATUS: NO_EVIDENCE_FOUND - No verifiable web sources found.]"

    formatted_text = []

    for idx, item in enumerate(evidence_list, 1):
        formatted_text.append( 
        f"sources [{idx}]({item.get("domain", "Unknown")}):\n"
        f"Title: {item.get("title","Untitled Source")}\n"
        f"Snippet: {item.get("snippet", "No snippet available.")}"
        )
    return "\n\n".join(formatted_text)