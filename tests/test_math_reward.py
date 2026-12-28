from decimal import Decimal

import pytest

from pocketrl.rewards import resolve_reward, score_batch


pytest.importorskip("math_verify")
pytest.importorskip("pylatexenc")

from pocketrl._math_grader import grade


def _score(pairs):
    rows = [{"prompt": "Give the exact value.", "answer": answer} for _, answer in pairs]
    completions = [rf"The answer is \boxed{{{text}}}." for text, _ in pairs]
    return score_batch(resolve_reward("boxed-math"), rows, completions)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("boundary", [2**53, 2**64, 10**40])
def test_boxed_integer_forms_match_only_the_exact_value(sign, boundary):
    values = [sign * (boundary + offset) for offset in range(-2, 3)]
    cases = []
    for value in values:
        for text in (str(value), f"{value:+d}.0", f"{value:,}.00", f"{value:+d}0E-1"):
            expected = Decimal(text.replace(",", ""))
            cases.extend((text, target, float(expected == target)) for target in values)
        # This spelling becomes numeric only after the grader processes LaTeX.
        text = rf"\mathrm{{{value}}}"
        cases.extend((text, target, float(value == target)) for target in values)

    scores = _score([(text, target) for text, target, _ in cases])
    for (text, target, expected), score in zip(cases, scores, strict=True):
        assert score == expected, (text, target)


@pytest.mark.parametrize(("text", "target"), [
    ("9.007199254740993e15", "9007199254740992"),
    ("- 9007199254740993", "-9007199254740992"),
    ("9007199254740992.1", "9007199254740992"),
    ("9007199254740992.00000011", "9007199254740992"),
    ("1e100", "10e10"),  # Math-Verify can read both as 100 times the constant E.
    ("1e400", "10e40"),
])
def test_boxed_distinct_numeric_values_do_not_match(text, target):
    assert Decimal(text.replace(" ", "")) != Decimal(target)
    assert _score([(text, target), (target, text)]) == [0.0, 0.0]


@pytest.mark.parametrize(("text", "target"), [
    ("+000123.", "123"),
    ("-0.00", "+.0"),
    ("+١٢٣", "123"),
    ("1_234.0_0", "1234"),
    ("1,234e2", "123400"),
    ("9,007,199,254,740,993e0", "9007199254740993"),
    ("1234,567", "1234567"),
    ("1.000,000", "1"),
    ("9.007199254740993e+15", "9007199254740993"),
    ("1e310", str(10**310)),
    ("1e309", "1e308*10"),
    ("(1e400,2)", "(10**400,2)"),
    ("0.99999999", "1"),
    ("1.00000000000000000001", "1"),
    ("1073741824.00000001", "1073741824"),
    ("-2147483648.0000001", "-2147483648"),
    ("1e-324", "0"),
    ("1,000.99999999", "1000"),
    ("1,000.99999999999999999999", "1001"),
])
def test_boxed_compatible_numeric_forms(text, target):
    assert _score([(text, target)]) == [1.0]


@pytest.mark.parametrize(("formatted", "plain"), [
    ("1,000.99999999", "1000.99999999"),
    ("-1,000.99999999", "-1000.99999999"),
    (r"\displaystyle 1000.99999999", "1000.99999999"),
    (r"\displaystyle -1000.99999999", "-1000.99999999"),
])
def test_boxed_matching_decimals_with_different_spelling(formatted, plain):
    assert _score([(formatted, plain), (plain, formatted)]) == [1.0, 1.0]


def test_boxed_large_integer_exponents_stay_compact():
    from pocketrl._math_grader import _normalize

    text = "1e10000"
    assert _score([(text, "10e9999")]) == [1.0]
    assert len(_normalize(text)) <= 309


@pytest.mark.parametrize(("text", "target"), [
    ("1,23", "123"),
    ("1,,234", "1234"),
    ("1,2345", "12345"),
    ("1,23,456", "123456"),
    ("1 or 234 or 567 or 891", "1234567891"),
    ("1 and 234 and 567 and 891", "1234567891"),
    ("_123", "123"),
    ("1__23", "123"),
    ("1e_2", "100"),
    ("NaN", "0"),
    ("inf", "0"),
    ("123abc", "123"),
    ("", "0"),
])
def test_boxed_invalid_numeric_forms_stay_incorrect(text, target):
    assert _score([(text, target)]) == [0.0]


@pytest.mark.parametrize("target", ["", "   ", r"\boxed{}", r"\boxed{ }"])
def test_missing_reference_gives_no_positive_reward(target):
    # Some rows of the paper training set have an empty answer. They must not
    # favor an empty completion over a numeric one during group centering.
    assert _score([(text, target) for text in ("", " ", r"\text{}", "0", "2")]) == [0.0] * 5


def test_blank_box_cannot_match_after_unit_normalization():
    # Removing units and spaces can reduce a nonempty expression to "".
    target = "a + b + c"
    texts = ["", "  ", r"\!", r"\text{ }", target, "a+b+c"]
    assert _score([(text, target) for text in texts]) == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]


@pytest.mark.parametrize("target", [r"\text{ }", "cm", "degree", "{}"])
@pytest.mark.parametrize("text", ["", " ", r"\!", r"\text{}", r"\text{ }"])
def test_empty_normalized_reference_rejects_formatting_only_predictions(text, target):
    assert _score([(text, target)]) == [0.0]
    assert grade(text, target, fast=True) is False
    assert grade(text, target, fast=False) is False


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize(("text", "target"), [(None, "0"), (None, r"\boxed{0}"), ("0", None)])
def test_grade_rejects_none_in_either_argument(text, target, fast):
    assert grade(text, target, fast=fast) is False


@pytest.mark.parametrize(("text", "target"), [
    ("a + b + c", "a+b+c"),
    ("a+b+c", "a + b + c"),
    ("0", "0"),
])
def test_valid_references_still_match(text, target):
    assert _score([(text, target)]) == [1.0]
    assert grade(text, target, fast=True) is True
    assert grade(text, target, fast=False) is True


def test_empty_reference_does_not_discard_other_answers():
    targets = ["", "0"]
    assert _score([("", targets), ("0", targets), ("0", 0)]) == [0.0, 1.0, 1.0]
