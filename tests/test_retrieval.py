import time 
from src.query_generator import generate_query
from src.search_retriever import fetch_and_filter_evidence,format_evidence_for_llm

def test_retrieval_pipeline():
    test_claims = [
        "Japan economy minister resigns over corruption alligations",
        "cops brought burger king for dylaan roof after his arrest",
        "cops bought the alleged church shooter burger king hours after killings",
        "canadian soldier injured at parliament hill shooting died in ottawa",
        "steve jobs was adopted. his biological father was abdulfattah jandali, a syrian muslim.",
        "why have there been more mass shootings under obama than the 4 previous presidents combined?",
        "family: @schwarzenegger's last act as governor stole justice from dead son.",
        "five hostages escape sydney cafe siege — live updates from @buzzfeedoz",
        "#wakeupamerica🇺🇸 who needs a #gun registry when #obama has all your personal information",
        "hostage-taker in supermarket siege killed, reports say. #parisattacks",
        "oh, you invented the pencil? #appleevent",
        "florida couple arrested for selling fake real estate on the moon #wtf15 👉🏿👉"
    ]

    print("\n==============================================================")
    print("             TESTING QUERY GENERATION AND SEARCH                ")
    print("==============================================================\n")

    for idx, claim in enumerate(test_claims, 1):
        print(f"--- Claim #{idx} ---")
        print(f"Original Query  : \"{claim}\"")

        start_q = time.time()
        search_query = generate_query(claim_text= claim)
        q_latency = round(time.time() - start_q, 2)
        print(f"Search Query    : \"{search_query}\" ({q_latency}s)")

        start_s = time.time()
        evidence = fetch_and_filter_evidence(claim_request=claim,query=search_query, max_snippets=3)
        s_latency = round(time.time() - start_s, 2)
        print(f"Search Latency  : {s_latency}s")
        print(f"Sources Found   : {len(evidence)}")

        print("\n[ Formated Context for LLM ]")
        print(format_evidence_for_llm(evidence))
        print("\n" + "="*100 + "\n")

        time.sleep(1)
if __name__ == "__main__":
    test_retrieval_pipeline()