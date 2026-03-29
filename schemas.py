"""
schemas.py - Pydantic models for shipment extraction output validation.
"""

from typing import Optional
from pydantic import BaseModel, field_validator, model_validator


VALID_PRODUCT_LINES = {"pl_sea_import_lcl", "pl_sea_export_lcl"}

VALID_INCOTERMS = {
    "FOB", "CIF", "CFR", "EXW", "DDP", "DAP", "FCA", "CPT", "CIP", "DPU"
}


class ShipmentExtraction(BaseModel):
    """Structured output for a single freight pricing enquiry email extraction."""

    id: str
    product_line: Optional[str] = None
    origin_port_code: Optional[str] = None
    origin_port_name: Optional[str] = None
    destination_port_code: Optional[str] = None
    destination_port_name: Optional[str] = None
    incoterm: Optional[str] = None
    cargo_weight_kg: Optional[float] = None
    cargo_cbm: Optional[float] = None
    is_dangerous: bool = False

    @field_validator("product_line")
    @classmethod
    def validate_product_line(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in VALID_PRODUCT_LINES:
            raise ValueError(f"Invalid product_line: {v!r}. Must be one of {VALID_PRODUCT_LINES}")
        return v

    @field_validator("incoterm")
    @classmethod
    def validate_incoterm(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            v = v.strip().upper()
            if v not in VALID_INCOTERMS:
                # Default to FOB for unrecognizable incoterms
                return "FOB"
        return v

    @field_validator("cargo_weight_kg", "cargo_cbm")
    @classmethod
    def validate_positive_numeric(cls, v: Optional[float]) -> Optional[float]:
        if v is not None:
            v = round(v, 2)
            if v < 0:
                return None
        return v

    @field_validator("origin_port_code", "destination_port_code")
    @classmethod
    def validate_port_code(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            v = v.strip().upper()
            # UN/LOCODE: 5 alphabetic characters
            if len(v) != 5 or not v.isalpha():
                return None
        return v

    model_config = {"populate_by_name": True}


class LLMExtractionRaw(BaseModel):
    """Raw LLM output before post-processing. More permissive for initial parsing."""

    origin_port_mentioned: Optional[str] = None
    destination_port_mentioned: Optional[str] = None
    incoterm: Optional[str] = None
    cargo_weight_kg: Optional[float] = None
    cargo_cbm: Optional[float] = None
    is_dangerous: bool = False
    weight_unit: Optional[str] = None  # "kg", "lbs", "mt" — for conversion
