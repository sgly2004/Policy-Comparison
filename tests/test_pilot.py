import json

import pytest

from policy_comparison.pilot import run


class StubGateway:
    def __init__(self, model, responses):
        self.model = model
        self.responses = iter(responses)

    def chat(self, messages, max_tokens):
        assert len(messages) == 2
        assert max_tokens > 0
        return json.dumps(next(self.responses)), {"seconds": 0, "tokens": 1}


def fixtures():
    items = [{"text": "采购申请须经审批。", "side": "external"},
             {"text": "采购申请由主管审批。", "side": "internal"}]
    registry = {"concepts": [{"id": "C1", "kind": "action", "label": "审批",
                             "mentions": [{"item": "I1", "quote": "审批"}, {"item": "I2", "quote": "审批"}]}]}
    candidate = {"items": [{"item": "I1", "unresolved": [], "rules": [
        {"modality": "obligation", "concepts": ["C1"], "quote": "须经审批",
         "trigger": "", "effect": "审批", "exception": ""}]},
        {"item": "I2", "unresolved": ["适用范围待确认"], "rules": []}]}
    review = {"reviews": [{"item": "I1", "verdict": "pass", "issues": []},
                          {"item": "I2", "verdict": "unknown", "issues": ["适用范围待确认"]}]}
    return items, registry, candidate, review


def test_pilot_keeps_unresolved_items_in_denominator():
    items, registry, candidate, review = fixtures()
    metrics, _ = run(items, StubGateway("primary", [registry, candidate]), StubGateway("reviewer", [review]))
    assert metrics["items"] == metrics["items_with_mentions"] == 2
    assert metrics["multi_item_proposals"] == 1
    assert metrics["rule_candidates"] == 1
    assert metrics["review_verdicts"] == {"pass": 1, "revise": 0, "unknown": 1}


@pytest.mark.parametrize("failure", ["quote", "concept", "review"])
def test_pilot_rejects_invalid_model_outputs(failure):
    items, registry, candidate, review = fixtures()
    if failure == "quote":
        registry["concepts"][0]["mentions"][0]["quote"] = "不存在的证据"
    elif failure == "concept":
        candidate["items"][0]["rules"][0]["concepts"] = ["missing"]
    else:
        review["reviews"][1]["verdict"] = "pass"
    if failure == "quote":
        with pytest.raises(ValueError, match="ungrounded mention"):
            run(items, StubGateway("primary", [registry, candidate]), StubGateway("reviewer", [review]))
        return
    metrics, _ = run(items, StubGateway("primary", [registry, candidate]), StubGateway("reviewer", [review]))
    assert metrics["verdicts_after_validation"]["revise"] == 1
    if failure == "concept":
        assert metrics["rejection_reasons"] == {"unbound concept": 1}


def test_cli_writes_private_details(tmp_path, monkeypatch, capsys):
    import stat
    import sys
    from policy_comparison import pilot

    items, registry, candidate, review = fixtures()
    output = tmp_path / "details.json"
    monkeypatch.setattr(sys, "argv", ["pilot", "--input", str(tmp_path), "--env-file",
                                     str(tmp_path / ".env"), "--local-output", str(output)])
    monkeypatch.setattr(pilot, "load_sample", lambda path, per_side: items)
    monkeypatch.setattr(pilot, "Gateway", lambda path, model: StubGateway(
        model, [registry, candidate] if model == "glm-pro" else [review],
    ))
    pilot.main()
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert json.loads(output.read_text())["details"]["items"] == items
    assert json.loads(capsys.readouterr().out)["items"] == 2
