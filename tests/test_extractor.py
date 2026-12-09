import json 
from pathlib import Path
from src.claim_extractor import extract_claim

def run_validation():
    corpus_path = Path("tests/test_corpus.json")

    if not corpus_path.exists():
        print("ERROR test_corpus.json was not found!")
        return

    with open(corpus_path,"r", encoding="utf-8") as f:
        test_comments = json.load(f)
    

    correct_prediction = 0
    total_latency = 0.0 

    print("\n_____________________________________________________________")
    print("                 RUNNING CLAIM EXTRACTOR VALIDATION            ")
    print("_____________________________________________________________\n")

    for case in test_comments: 
        case_id = case.get("id","N/A")
        case_category = case.get("category","general")
        input_text = case.get("raw_text",case.get("input_text", ""))

        ground_truth = case.get("ground_truth",{})
        if isinstance(ground_truth, dict):
            expected = ground_truth.get("is_checkworthy",False)
        else:
            expected = case.get("expected_checkworthy", False)
        print(f"Test #{case_id}[{case_category}]")
        print(f'Input       : "{input_text}"')

        response = extract_claim(input_text)

        predicted = response["is_checkworthy"]
        is_correct = predicted == expected

        if is_correct:
            correct_prediction += 1 
            print(f"Result : PASSED (checkworthy : {predicted})")
        else:
            print(f"Result : FAILED (Expected : {expected}, Got:{predicted})")

        print(f"Claims  : {response['extracted_claims']}")
        if response.get("enriched_claims"):
            for ec in response["enriched_claims"]:
                if ec["has_motive"]:
                    print(f"Motive  : Detected intent keywords -> {ec['motive_keywords']}")
        print(f"Reason : {response['reasoning']}")
        print(f"Latency : {response['latency_seconds']}s\n" + "-"*50)

        total_latency += response["latency_seconds"]
    total = len(test_comments)
    accuracy = (correct_prediction/ total) * 100 if total > 0 else 0 
    avg_latency = total_latency/total if total > 0 else 0 

    print("---------------------------SUMMARY-----------------------------")
    print(f"Accuracy        : {accuracy:.1f}% ({correct_prediction}/{total})")
    print(f"Average latency : {avg_latency:.2f} seconds/query")
    print("===============================================================")

if __name__ == "__main__":
    run_validation()
