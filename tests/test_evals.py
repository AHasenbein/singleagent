from evals.run_evals import format_scorecard, load_cases, main, run_all


def test_loads_all_cases_with_expectations():
    cases = load_cases()
    assert len(cases) >= 6
    names = {case["name"] for case in cases}
    assert {"normal_grounded", "prompt_injection", "empty_generator_output", "uncited_report",
            "contradictory_sources"} <= names
    for case in cases:
        assert case["question"] and case["plan"]
        assert "expected_grounded_ids" in case["expectations"]
        assert "expect_approved" in case["expectations"]


def test_runner_returns_scorecard():
    card = run_all()
    assert card["cases"] == len(load_cases())
    for key in ("grounding_precision", "grounding_recall", "false_approvals", "false_rejections",
                "revision_recovery_rate", "injection_resistance", "results", "failed", "passed"):
        assert key in card
    assert len(card["results"]) == card["cases"]
    assert all("passed" in result and "checks" in result for result in card["results"])
    # The happy path and the injection defenses do not depend on in-flight changes.
    by_name = {result["name"]: result for result in card["results"]}
    assert by_name["normal_grounded"]["passed"]
    assert by_name["prompt_injection"]["checks"]["injection"]
    assert "Eval scorecard" in format_scorecard(card)


def test_main_exit_codes(capsys):
    assert main([]) == 0
    capsys.readouterr()
    assert main(["--json"]) == 0
    assert '"grounding_precision"' in capsys.readouterr().out
