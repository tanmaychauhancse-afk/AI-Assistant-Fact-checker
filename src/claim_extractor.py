import re
import logging
import time
from typing import List, Dict, Any
from src.LLM_NLP import get_nlp, get_llm
nlp = get_nlp()

INTENT_INDICATORS = {"reward", "bribe", "stole", "steal", "punish", "celebrate", "secretly"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



def _extract_primary_anchor(doc) -> str:
    anchor_ents = [ent.text for ent in doc.ents if ent.label_ in {"ORG", "PERSON", "GPE"}]
    if anchor_ents:
        return anchor_ents[0]
    cap_subjects = [
        t.text for t in doc
        if t.dep_ in {"nsubj","nusubjpass","compound"} and (t.pos_ == "PROPN" or t.text[0].isupper())
    ]
    if cap_subjects:
        return cap_subjects[0]
    subject_tokens = [
        t.text for t in doc
        if t.dep_ in {"nsubj", "nsubjpass", "compound"} and t.pos_ =="NOUN"
    ]
    return subject_tokens[0] if subject_tokens else ""


def _has_named_anchor(doc) -> bool:
    return (
        any(ent.label_ in {"ORG", "PERSON", "GPE"} for ent in doc.ents)
        or any(t.pos_ == "PROPN" for t in doc)
        or any(t.dep_ in {"nsubj","nsubjpass","compound"} and t.text[0].isupper() for t in doc)
    )


def decompose_compound_claim(claim_text: str) -> List[str]:
    clean_claim = re.sub(r"[#@]([A-Za-z0-9]+)",r"\1",claim_text).strip()
    doc = nlp(clean_claim)

    all_claims: List[str] = [] 

    for sent in doc.sents:
        sent_doc = nlp(sent.text.strip())
        split_indices = [0]
        for token in sent_doc:
            if token.dep_ == "conj" and token.pos_ in {"VERB", "AUX"}:
                has_own_subject = any(child.dep_ in {"nsubj", "nsubjpass"} for child in token.children)
                if not has_own_subject:
                    continue
                left_edge = min(t.i for t in token.subtree)
                prev_token = sent_doc[left_edge - 1] if left_edge > 0 else None
                if left_edge > split_indices[-1] + 2 and prev_token and (prev_token.pos_ == "CCONJ" or prev_token.text == ","):
                    split_indices.append(left_edge)

        if len(split_indices) == 1:
            all_claims.append(sent.text.strip(" ."))
            continue

        split_indices.append(len(sent_doc))
        raw_clauses = []
        for i in range(len(split_indices) - 1):
            span = doc[split_indices[i]:split_indices[i + 1]]
            cleaned = re.sub(r"^(?:and|but|or|,)\s+|\s+(?:and|but|or|,)$", "", span.text.strip(), flags=re.IGNORECASE).strip(" ,.")
            if len(cleaned.split()) >= 3:
                raw_clauses.append(cleaned)
        if len(raw_clauses) <= 1: 
            all_claims.append(sent.text.strip(" ."))
            continue
        anchor = _extract_primary_anchor(nlp(raw_clauses[0]))
        all_claims.append(raw_clauses[0])
        for sub in raw_clauses[1:]:
            sub_doc = nlp(sub)
            if anchor and not _has_named_anchor(sub_doc) and anchor.lower() not in sub.lower():
                all_claims.append(f"{anchor} {sub}")
            else:
                anchor = _extract_primary_anchor(sub_doc) or anchor
                all_claims.append(sub)
            
    return all_claims if len(all_claims) > 1 else [claim_text]


def propagate_subject_context(claims: List[str]) -> List[str]:

    if len(claims) <= 1:
        return claims

    contextualized = []
    last_anchor = ""

    for claim in claims:
        doc = nlp(claim)
        if _has_named_anchor(doc):
            last_anchor = _extract_primary_anchor(doc) or last_anchor
            contextualized.append(claim)
        elif last_anchor and last_anchor.lower() not in claim.lower():
            contextualized.append(f"{last_anchor}: {claim}")
        else:
            last_anchor = _extract_primary_anchor(doc) or last_anchor
            contextualized.append(claim)

    return contextualized


def decompose_claim_motive(claim_text: str) -> dict:
    doc = nlp(text=claim_text)
    claim_words = {token.lemma_.lower() for token in doc}
    found_intent = claim_words.intersection(INTENT_INDICATORS)

    return {
        "has_motive": len(found_intent) > 0,
        "motive_keywords": list(found_intent)
    }

def extract_claim(text: str) -> Dict[str, Any]:
    start_time = time.time()
    clean_text = text.strip() if text else ""

    if not clean_text or len(clean_text) < 5:
        return {
            "is_checkworthy": False,
            "extracted_claims": [],
            "enriched_claims": [],
            "reasoning": "Text is too short or empty",
            "latency_seconds": round(time.time() - start_time, 3),
            "status": "skipped"
        }
    try:
        result = get_llm().extract(clean_text)

        raw_atomic: List[str] = []
        for raw_claim in result.extracted_claims:
            raw_atomic.extend(decompose_compound_claim(claim_text=raw_claim))

        atomic_claims = propagate_subject_context(raw_atomic)

        enriched_claims = []
        for claim in atomic_claims:
            motive_info = decompose_claim_motive(claim)
            enriched_claims.append({
                "claim_text": claim,
                "has_motive": motive_info["has_motive"],
                "motive_keywords": motive_info["motive_keywords"]
            })

        return {
            "is_checkworthy": result.is_checkworthy,
            "extracted_claims": atomic_claims,
            "enriched_claims": enriched_claims,
            "reasoning": result.reasoning,
            "latency_seconds": round(time.time() - start_time, 3),
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Error during extraction: {e}")
        return {
            "is_checkworthy": False,
            "extracted_claims": [],
            "enriched_claims": [],
            "reasoning": f"Extraction failed due to error: {str(e)}",
            "latency_seconds": round(time.time() - start_time, 3),
            "status": "error"
        }