import time
from src.pipeline import verify_comment_and_post, start_up


def run_pipeline_test_suite():
    test_post = [
        {
            "id": "POST-01",
            "description": "Viral tweet with a single checkworthy political claim",
            "text": "BREAKING: Japan economy minister Akira Amari just resigned over corruption allegation! #JapanNews @tokyonews",
            "expected_checkworthy": True,
        },
        {
            "id": "POST-02",
            "description": "Debunked rumor containing social media handles and hashtags",
            "text": "Unbelievable! Cops actually bought Dylan Roof Burger King to reward him right after his arrest. #WakeupAmerica @activist_hub",
            "expected_checkworthy": True,
        },
        {
            "id": "POST-03",
            "description": "Non-checkworthy opinion/personal post",
            "text": "I really love drinking hot coffee on rainy morning in Pune. It just makes my day so much better.",
            "expected_checkworthy": False,
        },
        {
            "id": "POST-04A",
            "description": "Multi-claim post with mixed accuracy (Adoption + Roswell 2024)",
            "text": "Steve Jobs was adopted and his biological father was abdulfattah jandali. Also alien spacecraft debris was recovered in Roswell in 2024!",
            "expected_checkworthy": True,
        },
        {
            "id": "POST-04B",
            "description": "Multi-claim post with compound Target clause",
            "text": "#charliehebdo suspects killed. Target boycott crosses 1 million signers, stock sinks by $1.5 billion",
            "expected_checkworthy": True,
        },
        {
            "id": "POST-05",
            "description": "News report yet to be analyzed",
            "text": "five hostages escape sydney cafe siege — live updates from @buzzfeedoz",
            "expected_checkworthy": True,
        },
        {
            "id": "POST-06",
            "description": "Political opinion framed as a rhetorical question",
            "text": "#wakeupamerica🇺🇸 who needs a #gun registry when #obama has all your personal information",
            "expected_checkworthy": False,
        },
        {
            "id": "POST-07",
            "description": "News report yet to be verified",
            "text": "hostage-taker in supermarket siege killed, reports say. #parisattacks",
            "expected_checkworthy": True,
        },
    ]

    # Warm up LLM + spaCy once before benchmarking so POST-01 isn't penalized by disk load
    warmup_start = time.time()
    start_up()
    print(f"Model warmup completed in {round(time.time() - warmup_start, 2)}s")

    print("\n=======================================================================")
    print("         RUNNING END-TO-END FACT-CHECKING PIPELINE VALIDATION            ")
    print("=======================================================================\n")

    summary_results = []

    for test in test_post:
        print(f"[{test['id']}] {test['description']}")
        print(f"Raw Input Text: \"{test['text']}\"")

        start_time = time.time()
        pipeline_output = verify_comment_and_post(test["text"])
        total_latency = round(time.time() - start_time, 2)

        actual_cw = pipeline_output["is_checkworthy"]
        gatekeeper_passed = actual_cw == test["expected_checkworthy"]
        ext_time = pipeline_output.get("extraction_time_sec", 0.0)

        print(f"Checkworthy     : {actual_cw} (Expected: {test['expected_checkworthy']} -> {'PASS' if gatekeeper_passed else 'FAIL'})")
        print(f"Extraction Time : {ext_time}s")

        if not actual_cw:
            print(f"Reasoning       : {pipeline_output.get('reasoning', 'No checkworthy claim detected.')}")
            summary_results.append((test["id"], gatekeeper_passed, "SKIPPED", 0.0, total_latency))
        else:
            claims_list = pipeline_output.get("result", [])
            print(f"Claims Processed: {len(claims_list)}\n")

            for idx, res in enumerate(claims_list, 1):
                print(f"    Claim #{idx}        : \"{res['claim']}\"")

                if res.get("has_motive"):
                    print(f"    Motive          : Detected intent keywords -> {res.get('motive_keywords', [])}")

                print(f"    Generated Query : \"{res['search_query']}\"")
                print(f"    Verdict         : {res['verdict']} (Confidence: {res['confidence']})")
                print(f"    Explanation     : {res['explanation']}")
                print(f"    Runtimes        : {res['times']}")

                sources = res.get("sources", [])
                if not sources:
                    print("    Sources         : No sources found.")
                else:
                    print(f"    Sources         : ({len(sources)})")
                    for s_idx, src in enumerate(sources, 1):
                        domain = src.get("domain", "unknown")
                        url = src.get("url", " ")
                        snippet = src.get("snippet", "").strip()
                        print(f"            [{s_idx}] {domain} ({url})")
                        print(f"            \"{snippet}\"")

                domains = [s["domain"] for s in sources]
                print(f"    Top Domains     : {', '.join(domains) if domains else 'None'}\n")

                claim_label = f"{test['id']}[{idx}/{len(claims_list)}]" if len(claims_list) > 1 else test["id"]
                summary_results.append((claim_label, gatekeeper_passed, res["verdict"], res["confidence"], total_latency))

            if not claims_list:
                summary_results.append((test["id"], gatekeeper_passed, "NONE", 0.0, total_latency))

        print(f"Total_latency = {total_latency}s")
        print("=" * 50 + "\n")
        time.sleep(1.0)

    print("============================= Validation Summary =================================")
    for post_id, passed, verdict, conf, latency in summary_results:
        status = "PASS" if passed else "FAIL"
        print(f"{post_id:<12} | Gatekeeper: {status:<4} | Verdict: {verdict:<15} | Conf: {conf:<5.2f} | {latency}s")
    print("==================================================================================")


if __name__ == "__main__":
    run_pipeline_test_suite()