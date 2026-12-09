import json 
from pathlib import Path

def load_corpus(filepath : str ="test/test_corpus.json"):
    path = Path(filepath)
    if not filepath:
        raise FileNotFoundError(f"The text Corpus file was not found at {filepath}")
    with open(path, "r",encoding="utf-8") as f: 
        return json.load(f)
if __name__ == "__main__":
    test_case = load_corpus()
    print(f"Loaded {len(test_case)} test cases.")
    for case in test_case:
        print(f"[{case['id']}] ({case['category']}) Checkworthy:{case['ground_truth']['is_checkworthy']}")