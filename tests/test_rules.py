from decimal import Decimal
from pathlib import Path

import pytest

from expense_pipeline.loaders import load_policy
from expense_pipeline.models import Claim, Decision, Document, Extraction
from expense_pipeline.rules import decide, find_duplicates

POLICY = load_policy(Path(__file__).resolve().parent.parent / "policy.json")
APPROVED, REJECTED, REVIEW = Decision.APPROVED, Decision.REJECTED, Decision.MANUAL_REVIEW


def item(amount, category, **extra):
    return {
        "description": f"{category} item", "amount": amount, "category": category,
        "is_alcohol": False, "is_personal": False, **extra,
    }


def facts(*items, **extra):
    data = {
        "vendor": "Shop", "document_number": "1/2026", "document_date": "2026-12-01",
        "is_credit_note": False, "currency": "EUR",
        "total": sum(Decimal(i["amount"]) for i in items), "line_items": items,
        "summary": "Something from Shop", "with_client": False, "purpose": "business",
        "purpose_explanation": "It is for work.", "description_matches": True, **extra,
    }
    return Extraction.model_validate(data)


def claim(amount, claim_id="1", document="a.pdf"):
    return Claim(claim_id, "Ana", "2026-12-02", Decimal(amount), "text", document)


def result(extraction, amount=None, duplicates=()):
    amount = extraction.total if amount is None else amount
    return decide(claim(amount), extraction, list(duplicates), POLICY)


NIGHT = {"nights": 1}
CLIENT = {"with_client": True, "client_name": "Beta Ltd"}


@pytest.mark.parametrize(
    ("extraction", "expected"),
    [
        (facts(item("30.00", "meal")), APPROVED),
        (facts(item("30.01", "meal")), REJECTED),
        (facts(item("80.00", "meal"), **CLIENT), APPROVED),
        (facts(item("80.01", "meal"), **CLIENT), REJECTED),
        (facts(item("50.00", "meal"), with_client=True), REVIEW),
        (facts(item("22.00", "meal", is_alcohol=True), **CLIENT), REJECTED),
        (facts(item("500.00", "transport", transport_type="public"), purpose="unclear"), APPROVED),
        (facts(item("14.00", "transport", transport_type="taxi")), APPROVED),
        (facts(item("14.00", "transport", transport_type="taxi"), purpose="personal"), REJECTED),
        (facts(item("14.00", "transport", transport_type="taxi"), document_time="03:10"), REVIEW),
        (facts(item("120.00", "accommodation", **NIGHT)), APPROVED),
        (facts(item("120.01", "accommodation", **NIGHT)), REJECTED),
        (facts(item("240.00", "accommodation", nights=2)), APPROVED),
        (facts(item("100.00", "accommodation")), REVIEW),
        (facts(item("200.00", "equipment")), APPROVED),
        (facts(item("200.01", "software")), REVIEW),
        (facts(item("150.00", "equipment"), item("60.00", "services")), REVIEW),
        (facts(item("60.00", "equipment", is_personal=True), purpose="personal"), REJECTED),
        (facts(item("60.00", "services"), purpose="unclear"), REVIEW),
        (facts(item("60.00", "services"), description_matches=False), REVIEW),
        (facts(item("60.00", "other")), REVIEW),
        (facts(item("-20.00", "equipment"), is_credit_note=True), REVIEW),
        (facts(item("5000.00", "meal"), currency="RSD"), REVIEW),
    ],
)
def test_decision(extraction, expected):
    outcome = result(extraction)
    assert outcome.decision is expected, outcome.reasoning
    assert ("Reviewer:" in outcome.reasoning) == (expected is REVIEW)


def test_limits_apply_to_each_part_of_a_hotel_bill():
    bill = facts(
        item("110.00", "accommodation", **NIGHT),
        item("20.00", "meal"),
        item("10.00", "transport", transport_type="other"),
    )
    outcome = result(bill)
    assert (outcome.decision, outcome.category.value) == (APPROVED, "accommodation")


def test_category_is_the_largest_total_not_the_largest_line():
    bill = facts(item("50.00", "equipment"), item("30.00", "services"), item("30.00", "services"))
    assert result(bill).category.value == "services"


def test_amount_mismatch_is_rejected_and_the_document_amount_is_reported():
    outcome = result(facts(item("10.00", "transport", transport_type="public")), amount="30.00")
    assert (outcome.decision, outcome.amount_eur) == (REJECTED, Decimal("10.00"))


def test_duplicate_goes_to_review_even_if_a_rule_is_broken():
    outcome = result(facts(item("95.00", "meal")), duplicates=["7"])
    assert outcome.decision is REVIEW
    assert "claim 7" in outcome.reasoning and "over the limit" in outcome.reasoning


def test_duplicates_are_found_by_content_and_by_document_number():
    claims = [claim("10", str(n), f"{n}.pdf") for n in range(1, 5)]
    documents = {
        "1": Document("1.pdf", "x", "same"), "2": Document("2.pdf", "x", "same"),
        "3": Document("3.pdf", "y", "c"), "4": Document("4.pdf", "z", "d"),
    }
    receipt = facts(item("10.00", "meal"))
    other = facts(item("10.00", "meal"), document_number="2/2026")
    extractions = {"1": other, "2": other, "3": receipt, "4": receipt}
    assert find_duplicates(claims, documents, extractions) == {
        "1": ["2"], "2": ["1"], "3": ["4"], "4": ["3"],
    }
