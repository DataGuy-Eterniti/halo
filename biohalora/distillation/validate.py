"""Deterministic biochemical validation of teacher answers, reusing chemistry/verify."""

from biohalora.verify import parse_json_object, verify_answer


def validate_response(example, response):
    """Grade a teacher response against the deterministic reference; return a structured verdict.

    Correctness is decided by verify_answer (units, tolerances, invalid-assumption status).
    A response is accepted only if it is a strict JSON object and grades correct; malformed,
    wrong-unit, wrong-value, unsupported-assumption and incorrect-rejection outputs are rejected.
    """
    verdict = {"accepted": False, "reason": None, "grade": None}
    if not isinstance(response, str) or not response.strip():
        verdict["reason"] = "empty_response"
        return verdict
    try:
        parse_json_object(response)
    except (ValueError, TypeError, RecursionError):
        verdict["reason"] = "malformed_json"
        return verdict
    grade = verify_answer(example, response)
    verdict["grade"] = grade
    if grade["correct"]:
        verdict["accepted"] = True
        verdict["reason"] = "correct"
    else:
        verdict["reason"] = grade["reason"]
    return verdict


def validate_many(examples, responses):
    """Validate aligned example/response pairs; returns per-item verdicts and an acceptance count."""
    if len(examples) != len(responses):
        raise ValueError("examples and responses must align")
    verdicts = [validate_response(e, r) for e, r in zip(examples, responses, strict=True)]
    return {"total": len(verdicts), "accepted": sum(v["accepted"] for v in verdicts), "verdicts": verdicts}
