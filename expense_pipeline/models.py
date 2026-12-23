"""Data structures shared by the pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Category(str, Enum):
    MEAL = "meal"
    TRANSPORT = "transport"
    ACCOMMODATION = "accommodation"
    EQUIPMENT = "equipment"
    SOFTWARE = "software"
    SERVICES = "services"
    OTHER = "other"


class Decision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    MANUAL_REVIEW = "MANUAL_REVIEW"


@dataclass(frozen=True)
class Claim:
    """One row of claims.csv."""

    id: str
    employee: str
    submitted_date: str
    amount_eur: Decimal
    description: str
    document: str


@dataclass(frozen=True)
class Document:
    """Text of one PDF and a hash of its content."""

    name: str
    text: str
    sha256: str


class LineItem(BaseModel):
    description: str
    amount: Decimal = Field(allow_inf_nan=False)
    category: Category
    is_alcohol: bool
    is_personal: bool
    nights: int | None = Field(default=None, ge=1)
    transport_type: Literal["public", "taxi", "other"] | None = None


class Extraction(BaseModel):
    """Facts the AI model reports about a claim and its document. No decision here."""

    vendor: str
    document_number: str | None = None
    document_date: str | None = None
    document_time: str | None = None
    is_credit_note: bool
    currency: str
    total: Decimal = Field(allow_inf_nan=False)
    line_items: list[LineItem] = Field(min_length=1)
    summary: str
    with_client: bool
    client_name: str | None = None
    purpose: Literal["business", "unclear", "doubtful", "personal"]
    purpose_explanation: str
    description_matches: bool
    mismatch_explanation: str | None = None


@dataclass(frozen=True)
class Result:
    """One row of results.csv."""

    id: str
    category: Category
    amount_eur: Decimal
    decision: Decision
    reasoning: str
