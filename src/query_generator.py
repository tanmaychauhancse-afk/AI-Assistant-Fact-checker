import re 
import logging 
from src.LLM_NLP import get_nlp

nlp = get_nlp()

logger = logging.getLogger(__name__)

CORE_DEPS = {"nsubj","nsubjpass","dobj","attr","pobj","ROOT","ccomp","xcomp","conj","parataxis"}
MODIFIER_DEPS = {"amod","compound","nummod","neg","acl","advmod"}
KEEP_FINE_TAGS = {"NNP","NNPS","JJR","JJS","RBR","RBS","CD"}
DROP_FINE_TAGS = {"WRB", "WP","WP$","WDT","UH","MD"}

NOISE_LEMMAS = { 
    "report", "reports","update","breaking","news","video",
    "claim","claims","reward","bribe","stole","steal","allegedly",
    "secretly","say","be","have","do","live","actually"
}
QUANTIFIER_WORDS = {"most","majority","half","all","every","none"}

def sanitize_input_text(text:str) -> str:
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\b(?:via|from|by)\s+@\w+","", text, flags= re.IGNORECASE)
    text = re.sub(r"[@#]","",text)
    text = re.sub(r"\b[a-zA-Z]+\d+\b","",text)
    text = text.encode("ascii", "ignore").decode("utf-8")
    return re.sub(r"\s+"," ",text).strip()

def generate_query(claim_text: str ) -> str :
    clean_claim = sanitize_input_text(claim_text)
    if not clean_claim : return ""

    doc = nlp(clean_claim)
    selected_tokens = {}

    for token in doc: 
        lemma = token.lemma_.lower()
        if token.is_punct or token.is_space or lemma in NOISE_LEMMAS: continue
        if token.is_oov and not token.text[0].isupper() and token.tag_ not in {"NNP","NNPS"} and token.ent_type_ not in {"PERSON","ORG","GPE","NORP"}: continue
        if token.tag_ in DROP_FINE_TAGS: continue 

        is_quantifier = (lemma in QUANTIFIER_WORDS)
        is_core = (token.dep_ in CORE_DEPS or token.pos_== "PROPN" or bool(token.ent_type_)) and not token.is_stop
        is_final_signal = token.tag_ in KEEP_FINE_TAGS
        is_attached_mod = ( 
            token.dep_ in MODIFIER_DEPS
            and token.head.dep_ in CORE_DEPS
            and not token.is_stop
        )
        if is_core or is_final_signal or is_attached_mod or is_quantifier: selected_tokens[token.i] = token 
    ordered_tokens = [selected_tokens[idx] for idx in sorted(selected_tokens.keys())]

    if len(ordered_tokens) > 7: 
        base_doc = nlp(clean_claim)
        while len(ordered_tokens) > 7: 
            best_subset = None 
            highest_sim = -1.0 
            for i, candidates  in enumerate(ordered_tokens):
                if candidates.ent_type_ or candidates.dep_ in {"nsubj","nsubjpass","conj"} or candidates.tag_ in {"JJR","RBR"} or candidates.lemma_.lower() in QUANTIFIER_WORDS: continue
                trial = ordered_tokens[:i] + ordered_tokens[i+ 1:]
                trial_doc = nlp(" ".join(t.text for t in trial))
                sim = base_doc.similarity(trial_doc) if (base_doc.vector_norm and trial_doc.vector_norm) else 0.0
                if sim > highest_sim: 
                    highest_sim = sim 
                    best_subset = trial 
            if best_subset is None: break 
            ordered_tokens = best_subset 
                    
    query_string = " ".join([t.text for t in ordered_tokens]).strip()
    return query_string if len(query_string.split()) >= 2 else clean_claim
