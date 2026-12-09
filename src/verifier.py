import re
import logging
from collections import defaultdict
from typing import Dict, Any, Optional, List    
from src.LLM_NLP import get_llm, get_nlp, VerificationSchema

nlp = get_nlp()
logger = logging.getLogger(__name__)

HARD_CONSTRAINT_LABELS = {
    "DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY",
    "MONEY", "PERCENT"
}
SOFT_CONSTRAINT_LABELS = {"GPE", "LOC", "PERSON", "ORG"}
NUMBERIC_ONLY_LABELS = {"CARDINAL","ORDINAL","QUANTITY","MONEY","PERCENT"}
MAJORITY_QUANTIFIERS = {"most", "majority"}
PERCENT_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%| percent)\b",re.IGNORECASE)

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20"
}

MULTIPLIERS = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
DURATION_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
    r"[\s-]+(second|minute|hour|day|week|month|year)s?(?:[\s-]+old)?\b",
    re.IGNORECASE,
)

def _extact_duration(text: str) -> set[str]:
    matches = set()
    for num_raw, unit_raw in DURATION_PATTERN.findall(text.lower()):
        num = NUMBER_WORDS.get(num_raw, num_raw)
        unit = unit_raw.rstrip("s")
        matches.add(f"{num} {unit}")
    return matches

def _normalize_entity(text: str) -> str:
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text.lower().strip())
    doc = nlp(cleaned)
    tokens = []
    for t in doc:
        if t.is_stop or t.is_punct or t.is_space:
            continue
        lemma = t.lemma_.strip()
        tokens.append(NUMBER_WORDS.get(lemma, lemma))

    folded_tokens = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if i + 1 < len(tokens) and tokens[i + 1] in MULTIPLIERS:
            try:
                val = float(tok) * MULTIPLIERS[tokens[i + 1]]
                folded_tokens.append(str(int(val)) if val.is_integer() else str(val))
                i += 2
                continue
            except ValueError:
                pass
        if tok in MULTIPLIERS:
            folded_tokens.append(str(MULTIPLIERS[tok]))
        else:
            folded_tokens.append(tok)
        i += 1

    return " ".join(folded_tokens).strip() or cleaned


def _entities_match(claim_ent: str, evidence_ent_set: set) -> bool:
    return  any(claim_ent == ev_ent or claim_ent in ev_ent or ev_ent in claim_ent
             for ev_ent in evidence_ent_set
    )

def analyze_structural_alignment(claim: str, evidence_sources: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    if not evidence_sources:
        return {"summary": "", "has_hard_conflict": False, "hard_conflicts": [], "unverified_entities": [], missing_subjects : []}

    claim_doc = nlp(claim)
    combined_snippets = " ".join(s.get("snippet", "") for s in evidence_sources)
    evidence_doc = nlp(combined_snippets)

    all_labels = HARD_CONSTRAINT_LABELS | SOFT_CONSTRAINT_LABELS

    claim_ents = defaultdict(set)
    for d in _extact_duration(combined_snippets):
        claim_ents["DURATION"].add(d)
    for ent in claim_doc.ents:
        if ent.label_ in all_labels:
            if DURATION_PATTERN.search(ent.text): continue
            norm = _normalize_entity(ent.text)
            if ent.label_ in NUMBERIC_ONLY_LABELS and not re.search(r"\d", norm):
                continue
            claim_ents[ent.label_].add(norm)

    evidence_ents = defaultdict(set)
    for d in _extact_duration(combined_snippets):
        evidence_ents["DURATION"].add(d)
    for ent in evidence_doc.ents:
        if ent.label_ in all_labels:
            if DURATION_PATTERN.search(ent.text): continue
            norm = _normalize_entity(ent.text)
            if ent.label_ in NUMBERIC_ONLY_LABELS and not re.search(r"\d", norm):
                continue
            evidence_ents[ent.label_].add(norm)
    hard_conflicts = []
    soft_conflicts = []
    unverified = []

    for label, c_vals in claim_ents.items():
        e_vals = evidence_ents.get(label, set())
        for val in sorted(c_vals):
            if not _entities_match(val, e_vals):
                if e_vals:
                    msg = f"{label} mismatch (claim: '{val}' vs evidence: {sorted(e_vals)})"
                    if label in HARD_CONSTRAINT_LABELS:
                        hard_conflicts.append(msg)
                    else:
                        soft_conflicts.append(msg)
                else:
                    unverified.append(f"{label} '{val}' not found in evidence")

    claim_core_lemmas = {
        t.lemma_.lower() for t in claim_doc
        if t.pos_ in {"NOUN", "PROPN"} and not t.is_stop
    }
    claim_negated = any(t.dep_ == "neg" for t in claim_doc)

    relevant_ev_sents = [
        sent for sent in evidence_doc.sents
        if len(claim_core_lemmas.intersection({t.lemma_.lower() for t in sent})) >= 1
    ]

    evidence_negated = any(
        t.dep_ == "neg" for sent in relevant_ev_sents for t in sent
    )
    ev_lemmas = {t.lemma_.lower() for t in evidence_doc if not t.is_stop and not t.is_punct}
    required_subjects = [ 
        t.lemma_.lower() for t in claim_doc
        if t.dep_ in {"nsubj","nusubpass","conj"} and t.pos_ in {"NOUN","PROPN"} and not t.is_stop
    ]
    missing_subjects = [ subj for subj in required_subjects if subj not in ev_lemmas]
    claim_lemmas = {t.lemma_.lower() for t in claim_doc}

    notes = []
    if hard_conflicts:
        notes.append("CRITICAL DATA CONFLICTS: " + "; ".join(hard_conflicts) + ".")
    if soft_conflicts:
        notes.append("ENTITY DIFFERENCES (verify aliases): " + "; ".join(soft_conflicts) + ".")
    if unverified:
        notes.append("UNVERIFIED DETAILS: " + "; ".join(unverified) + ".")
    if relevant_ev_sents and claim_negated != evidence_negated:
        notes.append(
            f"Polarity difference: claim is {'negated' if claim_negated else 'affirmative'}, "
            f"while matching evidence contains {'negation' if evidence_negated else 'no negation'}."
        )
    # if claim_lemmas.intersection(MAJORITY_QUANTIFIERS):
    #     ev_percents = [float(p) for p in PERCENT_PATTERN.findall(combined_snippets)]
    #     if ev_percents and max(ev_percents) < 50.0:
    #         hard_conflicts.append(
    #             f"QUANTIFIER mismatch (claim asserts '{claim_lemmas.intersection(MAJORITY_QUANTIFIERS)}' while the evidence sites {ev_percents})"
    #         )
    if missing_subjects:
        notes.append(f"MISSING KEY SUBJECT IN EVIDENCE: {missing_subjects}")

    return {
        "summary": " ".join(notes),
        "has_hard_conflict": bool(hard_conflicts),
        "hard_conflicts": hard_conflicts,
        "unverified_entities": unverified,
        "missing_subjects": missing_subjects,
    }


def calibrate_confidence(raw_llm_conf: float, verdict: str, sources: Optional[list]) -> float:
    if verdict == "NOT_ENOUGH_INFO" or not sources:
        return 0.0

    domain_scores = [s.get("score", 1) for s in sources]
    max_score = max(domain_scores) if domain_scores else 1

    if max_score >= 3:
        cap = 0.95
    elif max_score == 2:
        cap = 0.78
    else:
        cap = 0.60

    sim_scores = [s.get("similarity_score", 0.5) for s in sources if "similarity_score" in s]
    avg_sim = sum(sim_scores) / len(sim_scores) if sim_scores else 0.50

    blended_score = (0.60 * raw_llm_conf) + (0.40 * avg_sim)
    calibrated = min(blended_score, cap)

    return round(max(0.05, calibrated), 2)

def verifiy_claim(claim: str, evidence_context: str, evidence_sources: Optional[list] = None) -> Dict[str, Any]:
    
    if not claim or not claim.strip():
        raise ValueError("Original claim must be given to ClaimVerifier.")
    
    if not evidence_context or "NO_EVIDENCE_FOUND" in evidence_context or not evidence_context.strip():
        return VerificationSchema(
            verdict="NOT_ENOUGH_INFO",
            confidence=0.0,
            explanation="No evidence was found."
        ).model_dump()

    alignment = analyze_structural_alignment(claim=claim, evidence_sources=evidence_sources)

    if alignment["has_hard_conflict"] and evidence_sources:
        conflict_str = "; ".join(alignment["hard_conflicts"])
        return VerificationSchema(
            verdict="REFUTES",
            confidence=calibrate_confidence(0.92, "REFUTES", evidence_sources),
            explanation=f"Evidence contradicts claim details: {conflict_str}"
        ).model_dump()
    
    
    alignment_block = (
        f"\nAutomated Entity & Polarity Check:\n{alignment['summary']}\n"
        if alignment["summary"] else ""
    )
    user_prompt = (
        f"Original Claim:\n\"{claim.strip()}\"\n\n"
        f"Retrieved Evidence:\n{evidence_context}\n"
        f"{alignment_block}\n"
        "Output valid JSON matching the schema."
    )

    try:
        raw_results = get_llm().verification(user_prompt)
        verdict = raw_results.verdict
        confidence = 0.0 if verdict == "NOT_ENOUGH_INFO" else calibrate_confidence(
            raw_llm_conf=raw_results.confidence,
            verdict=verdict,
            sources=evidence_sources
        )
        if verdict == "SUPPORTS" and alignment.get("missing_subjects"):
            missing_str = ", ".join(alignment["missing_subjects"])
            return VerificationSchema(
                verdict="NOT_ENOUGH_INFO",
                confidence=0.0,
                explanation=f"Retrived evidence does not match key subject(s): {missing_str}.",
            ).model_dump()
        if verdict == "SUPPORTS" and alignment["has_hard_conflict"]:
            verdict = "REFUTES"
            conflicts = alignment.get("hard_conflicts", [])
            conflict_str = "; ".join(conflicts)

        return VerificationSchema(
            verdict=verdict,
            confidence=confidence,
            explanation=raw_results.explanation
        ).model_dump()
        
    except Exception as e:
        logger.error(f"[ClaimVerifier Error]: {e}")
        return VerificationSchema(
            verdict="NOT_ENOUGH_INFO",
            confidence=0.0,
            explanation=f"Verification failed due to runtime error: {str(e)}"
        ).model_dump()