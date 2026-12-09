import time 
from src.verifier import verification

def test_verifier_module():
    test_case = [
        {
            "name":"Supported Claim Case",
            "claim":"Japan economy minister Akira Amari resigned following corruption allegations.",
            "evidence": ( 
                "Source [1] (apnews.com):\n"
                "Title: Japan economy minister quits over graft allegations\n"
                "Snippet: Akira Amari choked back tears as he announced his resignation following allegation that he accepted money from construction company."
            ),
            "expected":"SUPPORTS"
        },

        {
            "name": "Refuted / Debunked Claim Case",
            "claim": "Police bought Dylaan Roof Burger King to reward him for his actions.",
            "evidence": ( 
                "Source [1] (snopes.com):\n"
                "Title: Did Police Take Dylann Roof to Burger King?\n"
                "Snippet: Police provided Roof with a meal from Burger King because he had not eaten since his arrest 16 hours prior, standart protocal during extended interrogation, not as a reward." 
            ),
            "expected":"REFUTES"
        },
        {
            "name": "Insufficient Evidence Case",
            "claim": "Alien spacecraft crashed in Roswell in 1947",
            "evidence":"[STATUS: NO_EVIDENCE_FOUND - No credible web sources found.]",
            "expected":"NOT_ENOUGH_INFO"
        },
        {
            "name": "Direct Support (Breaking News)",
            "claim": "Five hostages escaped the Sydney cafe siege during the live standoff.",
            "evidence": (
                "Source [1] (bbc.com):\n"
                "Title: As it happened: Sydney cafe siege - BBC News\n"
                "Snippet: Five people have run out of the Lindt Cafe in Sydney where a gunman has been holding hostages for several hours."
            ),
            "expected": "SUPPORTS"
        },
        {
            "name": "Direct Refute (Misattributed Statistic)",
            "claim": "More mass shootings occurred under Obama than under the previous four presidents combined.",
            "evidence": (
                "Source [1] (politifact.com):\n"
                "Title: Checking claims on presidential mass shooting statistics\n"
                "Snippet: Data shows mass shooting incidents under Obama did not exceed the combined total of Bush, Clinton, Bush Sr., and Reagan."
            ),
            "expected": "REFUTES"
        },
        {
            "name": "Direct Refute (Satire / Hoax)",
            "claim": "Russian Olympic team ran out of clean urine samples during the games.",
            "evidence": (
                "Source [1] (factcheck.org):\n"
                "Title: Satirical report on Russian urine samples shared as real news\n"
                "Snippet: The story originated from a satirical satire outlet and was not reported by any official Olympic authority or credible news organization."
            ),
            "expected": "REFUTES"
        },
        {
            "name": "Ambiguous Evidence (Irrelevant Results)",
            "claim": "Local cafe owner in Pune won the national lottery yesterday.",
            "evidence": (
                "Source [1] (timesofindia.indiatimes.com):\n"
                "Title: Cafe culture grows in Pune\n"
                "Snippet: Pune sees a rapid rise in new artisanal coffee shops across the city."
            ),
            "expected": "NOT_ENOUGH_INFO"
        },
        {
            "name": "Partial Context Mismatch",
            "claim": "Arnold Schwarzenegger stole money from his son's trust fund.",
            "evidence": (
                "Source [1] (latimes.com):\n"
                "Title: Controversy over Schwarzenegger clemency decision\n"
                "Snippet: Critics complained that Governor Arnold Schwarzenegger's reduction of Esteban Nunez's sentence hurt victims' families."
            ),
            "expected": "NOT_ENOUGH_INFO"
        }
    ]
    print("\n=======================================================")
    print("         RUNNING NLI TRUTH VERIFIER VALIDATION           ")
    print("=======================================================\n")

    for idx, case in enumerate(test_case, 1 ):
        print(f"Test #{idx}: {case['name']}")
        print(f"Claim   :\"{case['claim']}\"")

        start_time = time.time()
        result = verification(claim=case["claim"], evidence_context=case["evidence"])
        latency = round(time.time() - start_time, 2)

        print(f"Verdict : {result['verdict']} (Expected: {case['expected']})")
        print(f"evidence: {case['evidence']}")
        print(f"Conf    : {result['confidence']}")
        print(f"Reason  : {result['explanation']}")
        print(f"Latency : {latency}s")
        print("-"*50 + "\n")

if __name__ == "__main__":
    test_verifier_module()
