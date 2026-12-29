from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.phase1_nlp_pseudolabeling import (
    TARGETS,
    _get_terminator_ids,
    build_prompt,
    compute_gold_metrics,
    parse_args,
    parse_response,
)


def _valid_dict(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = dict.fromkeys(TARGETS, 0)
    payload.update(overrides)
    return payload


def test_build_prompt_contains_all_targets():
    prompt = build_prompt("Mild medial meniscus tear.")
    for target in TARGETS:
        assert target in prompt
    assert "Mild medial meniscus tear." in prompt


def test_parse_response_valid_json():
    payload = "<thinking>ACL intact.</thinking>" + json.dumps(_valid_dict(ACL=1))
    result, clean, status = parse_response(payload)
    assert clean is True
    assert status == "ok"
    assert result["ACL"] == 1
    assert all(result[t] == 0 for t in TARGETS if t != "ACL")


def test_parse_response_ignores_braces_in_thinking_and_trailing_text():
    payload = (
        "<thinking>Checking {ACL} and {MCL} carefully.</thinking>\n"
        "```json\n"
        f"{json.dumps(_valid_dict(Effusion=1))}\n"
        "```\n"
        "Note: {done}"
    )
    result, clean, status = parse_response(payload)
    assert clean is True
    assert status == "ok"
    assert result["Effusion"] == 1


def test_parse_response_catches_misspelled_and_missing_keys():
    payload = '{"AoCL": 1, "MCL": 0}'
    result, clean, status = parse_response(payload)
    assert clean is False
    assert "unexpected_keys" in status
    assert "missing_keys" in status
    assert result["MCL"] == 0
    assert pd.isna(result["ACL"])


@pytest.mark.parametrize("bad_value", [2, -1, True, False, 0.5, "yes", "1", None])
def test_parse_response_rejects_non_binary_values(bad_value: object):
    payload = json.dumps(_valid_dict(ACL=bad_value))
    result, clean, status = parse_response(payload)
    assert clean is False
    assert "invalid_values" in status
    assert pd.isna(result["ACL"])
    assert result["MCL"] == 0


def test_parse_response_rejects_empty_and_missing_brackets():
    for raw in ("", "No JSON here", "   "):
        result, clean, status = parse_response(raw)
        assert clean is False
        assert status == "no_brackets"
        assert all(pd.isna(result[t]) for t in TARGETS)


def test_parse_response_handles_malformed_json():
    result, clean, status = parse_response("<thinking>x</thinking>{bad json}")
    assert clean is False
    assert status == "json_decode_error"
    assert pd.isna(result["ACL"])


def test_compute_gold_metrics_flags_unparsed_target_as_failed():
    labeled = pd.DataFrame([_valid_dict(ACL=1), _valid_dict(ACL=0), _valid_dict(ACL=1), _valid_dict(ACL=0)])
    preds = pd.DataFrame([_valid_dict(ACL=1), _valid_dict(ACL=0), _valid_dict(ACL=1), _valid_dict(ACL=1)])
    # Simulate total parse failure on Synovitis (must FAIL gate, never pass via NaN)
    preds["Synovitis"] = pd.NA
    # Simulate single-class perfect agreement on Fracture (kappa undefined -> None)
    metrics, dropped = compute_gold_metrics(labeled, preds, acc_threshold=0.70)

    assert metrics["ACL"]["accuracy"] == pytest.approx(0.75)
    assert metrics["ACL"]["f1"] == pytest.approx(0.8)
    assert metrics["ACL"]["passed"] is True
    assert "ACL" not in dropped

    assert metrics["Synovitis"]["n_parsed"] == 0
    assert metrics["Synovitis"]["accuracy"] == 0.0
    assert metrics["Synovitis"]["passed"] is False
    assert "Synovitis" in dropped

    assert metrics["Fracture"]["cohen_kappa"] is None
    assert metrics["Fracture"]["passed"] is True


def test_get_terminator_ids_excludes_unk_token():
    tok_with_unk = SimpleNamespace(
        eos_token_id=2,
        unk_token_id=0,
        convert_tokens_to_ids=lambda _t: 0,
    )
    assert _get_terminator_ids(tok_with_unk) == [2]

    tok_llama3 = SimpleNamespace(
        eos_token_id=128001,
        unk_token_id=None,
        convert_tokens_to_ids=lambda _t: 128009,
    )
    assert _get_terminator_ids(tok_llama3) == [128001, 128009]


def test_parse_args_validates_bounds():
    with pytest.raises(SystemExit):
        parse_args(["--data-dir", "/tmp/rsna", "--start", "10", "--end", "5"])
    with pytest.raises(SystemExit):
        parse_args(["--data-dir", "/tmp/rsna", "--acc-threshold", "1.5"])
