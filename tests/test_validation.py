import pytest

from app.validators import ValidationError, validate_mix_payload


VALID = {
    "cement": 350,
    "slag": 0,
    "fly_ash": 0,
    "water": 190,
    "superplasticizer": 0,
    "coarse_aggregate": 1000,
    "fine_aggregate": 800,
    "age": 28,
    "model": "random_forest",
}


def test_valid_payload():
    mix = validate_mix_payload(VALID, require_model=True)
    assert mix["cement"] == 350
    assert mix["model"] == "random_forest"


def test_missing_field():
    payload = dict(VALID)
    payload.pop("water")
    with pytest.raises(ValidationError):
        validate_mix_payload(payload)


def test_non_numeric():
    payload = dict(VALID)
    payload["age"] = "twenty-eight"
    with pytest.raises(ValidationError):
        validate_mix_payload(payload)


def test_unknown_model():
    payload = dict(VALID)
    payload["model"] = "magic_forest"
    with pytest.raises(ValidationError):
        validate_mix_payload(payload)


def test_out_of_hard_bounds():
    payload = dict(VALID)
    payload["cement"] = 5000
    with pytest.raises(ValidationError):
        validate_mix_payload(payload)
