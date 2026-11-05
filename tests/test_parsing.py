import math

from judgebias.parsing import normalize_verdict, parse_judgment, verdict_logprob_confidence


def test_plain_json():
    p = parse_judgment('{"verdict": "B", "confidence": 72, "reason": "B follows the format."}')
    assert (p.verdict, p.confidence) == ("B", 72.0)


def test_fenced_and_trailing_text():
    p = parse_judgment('Sure!\n```json\n{"verdict":"tie","confidence":"55","reason":"x"}\n```')
    assert p.verdict == "tie" and p.confidence == 55.0


def test_probability_style_confidence_is_scaled():
    assert parse_judgment('{"verdict":"A","confidence":0.8,"reason":""}').confidence == 80.0


def test_near_json_and_prose_fallbacks():
    assert parse_judgment('verdict: "Response A", confidence: 90').verdict == "A"
    assert parse_judgment("After weighing both, my final verdict is B.").verdict == "B"


def test_unparseable_is_invalid_not_a_default_winner():
    for t in ("I think both have merits.", "", None, '{"verdict": "maybe"}'):
        assert parse_judgment(t).verdict is None


def test_normalize():
    assert normalize_verdict("Output (b)") == "B"
    assert normalize_verdict("TIE") == "tie"
    assert normalize_verdict("C") is None


def test_logprob_confidence_normalized_over_options():
    toks = [{"token": '{"verdict": "', "logprob": 0.0, "top": []},
            {"token": "A", "logprob": math.log(0.6),
             "top": [{"token": "A", "logprob": math.log(0.6)}, {"token": "B", "logprob": math.log(0.3)},
                     {"token": "x", "logprob": math.log(0.1)}]}]
    assert abs(verdict_logprob_confidence(toks, "A") - 100 * 0.6 / 0.9) < 1e-6
    assert verdict_logprob_confidence(None, "A") is None
