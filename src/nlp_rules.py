import re
import time
import logging
from collections import defaultdict
from typing import Callable, List, Dict, Any, Optional
from src.LLM_NLP import get_nlp, get_llm, parse_doc, VerificationSchema

nlp = get_nlp()
logger = logging.getLogger(__name__)

HARD_CONSTRAINT_LABELS = {
    "DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY",
    "MONEY", "PERCENT", "DURATION",
}
SOFT_CONSTRAINT_LABELS = {"GPE", "LOC", "PERSON", "ORG"}
NUMERIC_ONLY_LABELS = {"CARDINAL", "ORDINAL", "QUANTITY", "MONEY", "PERCENT"}
MAJORITY_QUANTIFIERS = {"most", "majority"}
PERCENT_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent)\b", re.IGNORECASE)

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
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

CORE_DEPS = {"nsubj", "nsubjpass", "dobj", "attr", "pobj", "ROOT", "ccomp", "xcomp", "conj", "parataxis"}
MODIFIER_DEPS = {"amod", "compound", "nummod", "neg", "acl", "advmod"}
KEEP_FINE_TAGS = {"NNP", "NNPS", "JJR", "JJS", "RBR", "RBS", "CD"}
DROP_FINE_TAGS = {"WRB", "WP", "WP$", "WDT", "UH", "MD"}

NOISE_LEMMAS = {
    "report", "reports", "update", "breaking", "news", "video",
    "claim", "claims", "reward", "bribe", "stole", "steal", "allegedly",
    "secretly", "say", "be", "have", "do", "live", "actually", "hashtag",
}
QUANTIFIER_WORDS = {"most", "majority", "half", "all", "every", "none"}
INTENT_INDICATORS = {"reward", "bribe", "stole", "steal", "punish", "celebrate", "secretly"}

POSSESSIVE_PRONOUNS = re.compile(r"\b(?:his|her|their)\b", re.IGNORECASE)
SUBJECT_PRONOUNS = re.compile(r"\b(?:he|she|they)\b", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_ATTRIBUTION_RE = re.compile(r"\b(?:via|from|by|cc)\s+@\w+", re.IGNORECASE)
_TRAILING_TAGS_RE = re.compile(r"(?:[\s.!?,;:-]+(?:[#@][A-Za-z0-9_]+))+\s*$")
_LEADING_TAGS_RE = re.compile(r"^(?:[#@][A-Za-z0-9_]+[\s,:-]+)+(?=[a-zA-Z])")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
_MENTION_RE = re.compile(r"@([A-Za-z0-9_]+)")
_CAMEL_RE = re.compile(r"([a-z])([A-Z])")
_ALNUM_NOISE_RE = re.compile(r"\b[a-zA-Z]+\d+\b")
_WHITESPACE_RE = re.compile(r"\s+")


def _resolve_pronouns(clause: str, anchor: str) -> str:
    if not anchor or anchor.lower() in clause.lower():
        return clause

    if POSSESSIVE_PRONOUNS.search(clause):
        possessive_anchor = f"{anchor}'" if anchor.endswith("s") else f"{anchor}'s"
        return POSSESSIVE_PRONOUNS.sub(possessive_anchor, clause, count=1)

    if SUBJECT_PRONOUNS.search(clause):
        return SUBJECT_PRONOUNS.sub(anchor, clause, count=1)

    return clause


def _split_hashtag_token(match: re.Match) -> str:
    tag = match.group(1)
    spaced = _CAMEL_RE.sub(r"\1 \2", tag)
    return spaced.replace("_", " ")


def normalize_social_text(text: str) -> str:
    """Strips trailing/leading tag clusters before extraction so metadata tags don't spawn fake claims."""
    cleaned = _URL_RE.sub("", text)
    cleaned = _ATTRIBUTION_RE.sub("", cleaned)
    cleaned = cleaned.encode("ascii", "ignore").decode("utf-8")
    cleaned = _TRAILING_TAGS_RE.sub("", cleaned)
    cleaned = _LEADING_TAGS_RE.sub("", cleaned)
    cleaned = _HASHTAG_RE.sub(_split_hashtag_token, cleaned)
    cleaned = _MENTION_RE.sub(r"\1", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _extract_primary_anchor(doc) -> str:
    anchor_ents = [ent.text for ent in doc.ents if ent.label_ in {"ORG", "PERSON", "GPE"}]
    if anchor_ents:
        return anchor_ents[0]
    cap_subjects = [
        t.text for t in doc
        if t.dep_ in {"nsubj", "nsubjpass", "compound"} and (t.pos_ == "PROPN" or t.text[0].isupper())
    ]
    if cap_subjects:
        return cap_subjects[0]
    subject_tokens = [
        t.text for t in doc
        if t.dep_ in {"nsubj", "nsubjpass", "compound"} and t.pos_ == "NOUN"
    ]
    return subject_tokens[0] if subject_tokens else ""


def _has_named_anchor(doc) -> bool:
    return (
        any(ent.label_ in {"ORG", "PERSON", "GPE"} for ent in doc.ents)
        or any(t.pos_ == "PROPN" for t in doc)
        or any(t.dep_ in {"nsubj", "nsubjpass", "compound"} and t.text[0].isupper() for t in doc)
    )


def decompose_compound_claim(claim_text: str) -> List[str]:
    clean_claim = _HASHTAG_RE.sub(_split_hashtag_token, claim_text)
    clean_claim = _MENTION_RE.sub(r"\1", clean_claim).strip()
    doc = parse_doc(clean_claim)

    all_claims: List[str] = []

    for sent in doc.sents:
        sent_doc = parse_doc(sent.text.strip())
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
            span = sent_doc[split_indices[i]:split_indices[i + 1]]
            cleaned = re.sub(
                r"^(?:and|but|or|,)\s+|\s+(?:and|but|or|,)$",
                "",
                span.text.strip(),
                flags=re.IGNORECASE,
            ).strip(" ,.")
            if len(cleaned.split()) >= 3:
                raw_clauses.append(cleaned)

        if len(raw_clauses) <= 1:
            all_claims.append(sent.text.strip(" ."))
            continue

        anchor = _extract_primary_anchor(parse_doc(raw_clauses[0]))
        all_claims.append(raw_clauses[0])
        for sub in raw_clauses[1:]:
            resolved = _resolve_pronouns(sub, anchor)
            sub_doc = parse_doc(resolved)
            if anchor and not _has_named_anchor(sub_doc) and anchor.lower() not in resolved.lower():
                all_claims.append(f"{anchor} {resolved}")
            else:
                anchor = _extract_primary_anchor(sub_doc) or anchor
                all_claims.append(resolved)

    return all_claims if len(all_claims) > 1 else [clean_claim]


def propagate_subject_context(claims: List[str]) -> List[str]:
    if len(claims) <= 1:
        return claims

    contextualized = []
    last_anchor = ""

    for claim in claims:
        resolved = _resolve_pronouns(claim, last_anchor)
        doc = parse_doc(resolved)
        if _has_named_anchor(doc):
            last_anchor = _extract_primary_anchor(doc) or last_anchor
            contextualized.append(resolved)
        elif last_anchor and last_anchor.lower() not in resolved.lower():
            contextualized.append(f"{last_anchor}: {resolved}")
        else:
            last_anchor = _extract_primary_anchor(doc) or last_anchor
            contextualized.append(resolved)

    return contextualized


def decompose_claim_motive(claim_text: str) -> dict:
    doc = parse_doc(claim_text)
    claim_words = {token.lemma_.lower() for token in doc}
    found_intent = claim_words.intersection(INTENT_INDICATORS)

    return {
        "has_motive": len(found_intent) > 0,
        "motive_keywords": list(found_intent),
    }


def extract_claim(
    text: str,
    on_token: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    start_time = time.time()
    clean_text = normalize_social_text(text) if text else ""

    if not clean_text or len(clean_text) < 5:
        return {
            "is_checkworthy": False,
            "extracted_claims": [],
            "enriched_claims": [],
            "reasoning": "Text is too short or empty after removing social metadata.",
            "latency_seconds": round(time.time() - start_time, 3),
            "status": "skipped",
        }
    try:
        result = get_llm().extract(clean_text, on_token=on_token)

        raw_atomic: List[str] = []
        for raw_claim in result.extracted_claims:
            if re.search(r"\bis a hashtag\b", raw_claim, re.IGNORECASE):
                continue
            raw_atomic.extend(decompose_compound_claim(claim_text=raw_claim))

        atomic_claims = propagate_subject_context(raw_atomic)

        if not result.is_checkworthy or not atomic_claims:
            return {
                "is_checkworthy": False,
                "extracted_claims": [],
                "enriched_claims": [],
                "reasoning": result.reasoning,
                "latency_seconds": round(time.time() - start_time, 3),
                "status": "success",
            }

        enriched_claims = []
        for claim in atomic_claims:
            motive_info = decompose_claim_motive(claim)
            enriched_claims.append({
                "claim_text": claim,
                "has_motive": motive_info["has_motive"],
                "motive_keywords": motive_info["motive_keywords"],
            })

        return {
            "is_checkworthy": True,
            "extracted_claims": atomic_claims,
            "enriched_claims": enriched_claims,
            "reasoning": result.reasoning,
            "latency_seconds": round(time.time() - start_time, 3),
            "status": "success",
        }
    except Exception as e:
        logger.error(f"Error during extraction: {e}")
        return {
            "is_checkworthy": False,
            "extracted_claims": [],
            "enriched_claims": [],
            "reasoning": f"Extraction failed due to error: {str(e)}",
            "latency_seconds": round(time.time() - start_time, 3),
            "status": "error",
        }


def sanitize_input_text(text: str) -> str:
    """Preserves hashtag terms for search queries while removing only '#' and '@handles'."""
    text = _URL_RE.sub("", text)
    text = _ATTRIBUTION_RE.sub("", text)
    text = text.replace("#", "")
    text = _MENTION_RE.sub("", text)
    text = _ALNUM_NOISE_RE.sub("", text)
    text = text.encode("ascii", "ignore").decode("utf-8")
    return _WHITESPACE_RE.sub(" ", text).strip()


def generate_query(claim_text: str) -> str:
    clean_claim = sanitize_input_text(claim_text)
    if not clean_claim:
        return ""

    doc = parse_doc(clean_claim)
    selected_tokens = {}

    for token in doc:
        lemma = token.lemma_.lower()
        if token.is_punct or token.is_space or lemma in NOISE_LEMMAS:
            continue
        if (
            token.is_oov
            and not token.text[0].isupper()
            and token.tag_ not in {"NNP", "NNPS"}
            and token.ent_type_ not in {"PERSON", "ORG", "GPE", "NORP"}
        ):
            continue
        if token.tag_ in DROP_FINE_TAGS:
            continue

        is_quantifier = lemma in QUANTIFIER_WORDS
        is_core = (token.dep_ in CORE_DEPS or token.pos_ == "PROPN" or bool(token.ent_type_)) and not token.is_stop
        is_final_signal = token.tag_ in KEEP_FINE_TAGS
        is_attached_mod = (
            token.dep_ in MODIFIER_DEPS
            and token.head.dep_ in CORE_DEPS
            and not token.is_stop
        )
        if is_core or is_final_signal or is_attached_mod or is_quantifier:
            selected_tokens[token.i] = token

    ordered_tokens = [selected_tokens[idx] for idx in sorted(selected_tokens.keys())]

    if len(ordered_tokens) > 7:
        while len(ordered_tokens) > 7:
            best_subset = None
            highest_sim = -1.0
            for i, candidate in enumerate(ordered_tokens):
                if (
                    candidate.ent_type_
                    or candidate.dep_ in {"nsubj", "nsubjpass", "conj"}
                    or candidate.tag_ in {"JJR", "RBR"}
                    or candidate.lemma_.lower() in QUANTIFIER_WORDS
                ):
                    continue
                trial = ordered_tokens[:i] + ordered_tokens[i + 1:]
                trial_doc = nlp.make_doc(" ".join(t.text for t in trial))
                sim = doc.similarity(trial_doc) if (doc.vector_norm and trial_doc.vector_norm) else 0.0
                if sim > highest_sim:
                    highest_sim = sim
                    best_subset = trial
            if best_subset is None:
                break
            ordered_tokens = best_subset

    query_string = " ".join([t.text for t in ordered_tokens]).strip()
    return query_string if len(query_string.split()) >= 2 else clean_claim


def _extract_duration(text: str) -> set[str]:
    matches = set()
    for num_raw, unit_raw in DURATION_PATTERN.findall(text.lower()):
        num = NUMBER_WORDS.get(num_raw, num_raw)
        unit = unit_raw.rstrip("s")
        matches.add(f"{num} {unit}")
    return matches


def _normalize_entity(text: str) -> str:
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text.lower().strip())
    doc = parse_doc(cleaned)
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
    return any(
        claim_ent == ev_ent or claim_ent in ev_ent or ev_ent in claim_ent
        for ev_ent in evidence_ent_set
    )


def analyze_structural_alignment(claim: str, evidence_sources: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    if not evidence_sources:
        return {
            "summary": "",
            "has_hard_conflict": False,
            "hard_conflicts": [],
            "unverified_entities": [],
            "missing_subjects": [],
        }

    claim_doc = parse_doc(claim)
    combined_snippets = " ".join(s.get("snippet", "") for s in evidence_sources)
    evidence_doc = parse_doc(combined_snippets)

    all_labels = HARD_CONSTRAINT_LABELS | SOFT_CONSTRAINT_LABELS

    claim_ents = defaultdict(set)
    for d in _extract_duration(claim):
        claim_ents["DURATION"].add(d)
    for ent in claim_doc.ents:
        if ent.label_ in all_labels:
            if DURATION_PATTERN.search(ent.text):
                continue
            norm = _normalize_entity(ent.text)
            if ent.label_ in NUMERIC_ONLY_LABELS and not re.search(r"\d", norm):
                continue
            claim_ents[ent.label_].add(norm)

    evidence_ents = defaultdict(set)
    for d in _extract_duration(combined_snippets):
        evidence_ents["DURATION"].add(d)
    for ent in evidence_doc.ents:
        if ent.label_ in all_labels:
            if DURATION_PATTERN.search(ent.text):
                continue
            norm = _normalize_entity(ent.text)
            if ent.label_ in NUMERIC_ONLY_LABELS and not re.search(r"\d", norm):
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

    claim_lemmas = {t.lemma_.lower() for t in claim_doc}
    if claim_lemmas.intersection(MAJORITY_QUANTIFIERS):
        ev_percents = [float(p) for p in PERCENT_PATTERN.findall(combined_snippets)]
        if ev_percents and max(ev_percents) < 50.0:
            hard_conflicts.append(
                f"QUANTIFIER mismatch (claim asserts 'most/majority' >50%, while evidence cites {ev_percents}%)"
            )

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
        if t.dep_ in {"nsubj", "nsubjpass", "conj"} and t.pos_ in {"NOUN", "PROPN"} and not t.is_stop
    ]
    missing_subjects = [subj for subj in required_subjects if subj not in ev_lemmas]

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
    if missing_subjects:
        notes.append(f"MISSING KEY SUBJECT IN EVIDENCE: {missing_subjects}.")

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


def verify_claim(
    claim: str,
    evidence_context: str,
    evidence_sources: Optional[list] = None,
    on_token: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    if not claim or not claim.strip():
        raise ValueError("Original claim must be given to ClaimVerifier.")

    if not evidence_context or "NO_EVIDENCE_FOUND" in evidence_context or not evidence_context.strip():
        return VerificationSchema(
            verdict="NOT_ENOUGH_INFO",
            confidence=0.0,
            explanation="No evidence was found.",
        ).model_dump()

    alignment = analyze_structural_alignment(claim=claim, evidence_sources=evidence_sources)

    if alignment["has_hard_conflict"] and evidence_sources:
        conflict_str = "; ".join(alignment["hard_conflicts"])
        return VerificationSchema(
            verdict="REFUTES",
            confidence=calibrate_confidence(0.92, "REFUTES", evidence_sources),
            explanation=f"Evidence contradicts claim details: {conflict_str}.",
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
        raw_results = get_llm().verify(user_prompt, on_token=on_token)
        verdict = raw_results.verdict

        if verdict == "SUPPORTS" and alignment.get("missing_subjects"):
            missing_str = ", ".join(alignment["missing_subjects"])
            return VerificationSchema(
                verdict="NOT_ENOUGH_INFO",
                confidence=0.0,
                explanation=f"Retrieved evidence does not mention key claim subject(s): {missing_str}.",
            ).model_dump()

        confidence = 0.0 if verdict == "NOT_ENOUGH_INFO" else calibrate_confidence(
            raw_llm_conf=raw_results.confidence,
            verdict=verdict,
            sources=evidence_sources,
        )

        return VerificationSchema(
            verdict=verdict,
            confidence=confidence,
            explanation=raw_results.explanation,
        ).model_dump()

    except Exception as e:
        logger.error(f"[ClaimVerifier Error]: {e}")
        return VerificationSchema(
            verdict="NOT_ENOUGH_INFO",
            confidence=0.0,
            explanation=f"Verification failed due to runtime error: {str(e)}",
        ).model_dump()