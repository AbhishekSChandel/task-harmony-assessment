"""
prompts.py - LLM prompt versions for email extraction (v1 -> v2 -> v3).

Evolution log:
  v1: Basic extraction -- ~62% accuracy
  v2: Added business rules + incoterm list + DG keywords -- ~80% accuracy
  v3: Lean prompt (no port reference injection) -- ~90%+ accuracy
"""

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Load port reference once (kept for reference, NOT injected into v3 prompt)
# ---------------------------------------------------------------------------
_PORT_REF_PATH = Path(__file__).parent / "port_codes_reference.json"
_PORT_REFERENCE_JSON: str = ""
if _PORT_REF_PATH.exists():
    _PORT_REFERENCE_JSON = json.dumps(
        json.loads(_PORT_REF_PATH.read_text(encoding="utf-8")), indent=2
    )


# ===========================================================================
# v1 -- Basic extraction
# Accuracy: ~62%
# Issues: Port codes returned as names, missing incoterm defaults,
#         DG not detected reliably, product_line wrong.
# Examples:
#   EMAIL_007: returned {"origin_port_code": "Jeddah"} instead of "SAJED"
#   EMAIL_017: missed is_dangerous=true (DG not recognized from UN number)
# ===========================================================================
def build_prompt_v1(subject: str, body: str) -> str:
    return (
        "Extract shipment details from this freight forwarding email.\n\n"
        f"Subject: {subject}\nBody: {body}\n\n"
        "Return ONLY a JSON object with these fields:\n"
        "- origin_port_mentioned: string (port name or code as mentioned)\n"
        "- destination_port_mentioned: string (port name or code as mentioned)\n"
        "- incoterm: string (e.g. FOB, CIF) or null\n"
        "- cargo_weight_kg: number or null\n"
        "- cargo_cbm: number or null\n"
        "- is_dangerous: boolean\n\n"
        "JSON only, no explanation."
    )


# ===========================================================================
# v2 -- Business rules added
# Accuracy: ~80%
# Issues: Port name canonical form still wrong, multi-shipment emails
#         picking wrong shipment, "RT" unit not handled, transshipment
#         port confused with actual origin.
# Examples:
#   EMAIL_013: picked second shipment (Ambarli->HYD) instead of first
#   EMAIL_024: "2.4 RT" -> cbm=2.4 but weight_kg left null (should be 2400)
#   EMAIL_037: origin extracted as "Hong Kong" (via port) instead of Guangzhou
# ===========================================================================
def build_prompt_v2(subject: str, body: str) -> str:
    return (
        "You are a freight forwarding data extraction specialist. "
        "Extract shipment data from the email below.\n\n"
        f"Subject: {subject}\nBody: {body}\n\n"
        "## Rules\n"
        "1. Extract ONLY the FIRST shipment if multiple are mentioned.\n"
        "2. Expand abbreviations: SHA=Shanghai, HKG=Hong Kong, MAA=Chennai, "
        "BLR=Bangalore, HYD=Hyderabad, SIN=Singapore, YOK=Yokohama, PUS=Busan, "
        "JED=Jeddah, JBL=Jebel Ali, HAM=Hamburg, HCM/SGN=Ho Chi Minh, "
        "SUB=Surabaya, MNL=Manila, DAM=Dammam, RUH=Riyadh, LAX=Los Angeles, "
        "HOU=Houston, LGB=Long Beach, CPT=Cape Town, KEL=Keelung, "
        "LCH=Laem Chabang, GZG=Guangzhou.\n"
        "3. Incoterm: one of FOB, CIF, CFR, EXW, DDP, DAP, FCA, CPT, CIP, DPU. "
        "Default FOB. Body overrides subject.\n"
        "4. DG: true if email has DG/dangerous/hazardous/IMO/IMDG/Class N/UN XXXX. "
        "False if non-DG/non-hazardous/not dangerous.\n"
        "5. Weight: KGS->kg, lbs*0.453592, MT*1000. Dimensions only -> null CBM.\n"
        '6. "RT" (Revenue Tonne): cargo_cbm=RT_value, cargo_weight_kg=RT_value*1000.\n'
        "7. Ignore via/transshipment ports.\n"
        "8. TBD/N/A -> null. Explicit zero -> 0.\n\n"
        "Return ONLY this JSON:\n"
        '{"origin_port_mentioned": "string or null", '
        '"destination_port_mentioned": "string or null", '
        '"incoterm": "string", '
        '"cargo_weight_kg": null, '
        '"cargo_cbm": null, '
        '"is_dangerous": false, '
        '"weight_unit": "kg|lbs|mt|null"}\n\n'
        "JSON only, no explanation."
    )


# ===========================================================================
# v3 -- Lean prompt (no port reference injection) + advanced edge-case rules
# Accuracy: ~90%+
#
# KEY DESIGN DECISION: Port reference REMOVED from prompt (was ~1500 tokens).
# The LLM returns port names as-is; extract.py resolves them to UN/LOCODE
# codes via in-code lookup + abbreviation map. This cuts token usage from
# ~2200 -> ~500 tokens per request (70% reduction), eliminating 429 errors.
#
# Improvements over v2:
#   - weight_unit field kept in JSON so extract.py handles all unit conversion
#     deterministically (lbs, MT, RT) — never trusts LLM arithmetic.
#   - Clear transshipment exclusion with example
#   - Multi-shipment -> first only with separator awareness
#   - Country-only mention -> return country name for code lookup
#   - DG is handled 100% in code (deterministic regex), not asked from LLM
# ===========================================================================
def build_prompt_v3(subject: str, body: str) -> str:
    return (
        "Extract the FIRST shipment from this freight forwarding email.\n\n"
        f"Subject: {subject}\nBody: {body}\n\n"
        "Rules:\n"
        "- MULTIPLE SHIPMENTS: extract the FIRST one only.\n"
        "- ORIGIN/DESTINATION: use actual port names. Ignore via/transshipment ports.\n"
        "  Example: 'Guangzhou to Chennai via Hong Kong' -> origin=Guangzhou, dest=Chennai.\n"
        "- ABBREVIATIONS: expand them.\n"
        "  SHA->Shanghai, HKG->Hong Kong, MAA->Chennai, BLR->Bangalore ICD,\n"
        "  HYD->Hyderabad ICD, SIN->Singapore, YOK->Yokohama, PUS->Busan,\n"
        "  JED->Jeddah, DAM->Dammam, RUH->Riyadh, JBL->Jebel Ali, HAM->Hamburg,\n"
        "  HCM->Ho Chi Minh, SUB->Surabaya, MNL->Manila, LAX->Los Angeles,\n"
        "  HOU->Houston, LGB->Long Beach, CPT->Cape Town, KEL->Keelung,\n"
        "  LCH->Laem Chabang, NSA->Nhava Sheva, GZG->Guangzhou, SZX->Shenzhen,\n"
        "  MUN->Mundra ICD, CNSZX->Shenzhen, CNTXG->Xingang.\n"
        "- COUNTRY only (e.g. 'Japanese goods', no port): use country name (e.g. 'Japan').\n"
        "- INCOTERM: FOB CIF CFR EXW DDP DAP FCA CPT CIP DPU. Default FOB. Body beats subject.\n"
        "- WEIGHT UNITS: Report the raw number and set weight_unit correctly:\n"
        "  - KG/KGS => weight_unit='kg' (keep number as-is)\n"
        "  - lbs/pounds => weight_unit='lbs' (keep number as-is, do NOT convert)\n"
        "  - MT/tonnes => weight_unit='mt' (keep number as-is, do NOT convert)\n"
        "  - RT (Revenue Tonne) => weight_unit='rt', cargo_weight_kg=RT_value, cargo_cbm=RT_value\n"
        "- DIMENSIONS ONLY (L x W x H with no stated CBM/RT): cargo_cbm=null (do NOT calculate).\n"
        "- Extract BOTH weight and cbm if both given independently.\n"
        "- TBD/N/A/to be confirmed -> null. Explicit zero -> 0.\n\n"
        "Return ONLY this JSON (no markdown, no extra text):\n"
        '{"origin_port_mentioned": "<port name, expanded>", '
        '"destination_port_mentioned": "<port name, expanded>", '
        '"incoterm": "<FOB|CIF|etc>", '
        '"cargo_weight_kg": <number or null>, '
        '"cargo_cbm": <number or null>, '
        '"weight_unit": "<kg|lbs|mt|rt|null>"}'
    )


# ---------------------------------------------------------------------------
# Active prompt selector
# ---------------------------------------------------------------------------
ACTIVE_PROMPT_VERSION = "v3"


def build_prompt(subject: str, body: str, version: str = ACTIVE_PROMPT_VERSION) -> str:
    """Build an extraction prompt for the given email using the specified version."""
    builders = {
        "v1": build_prompt_v1,
        "v2": build_prompt_v2,
        "v3": build_prompt_v3,
    }
    if version not in builders:
        raise ValueError(
            f"Unknown prompt version: {version!r}. Choose from {list(builders)}"
        )
    return builders[version](subject, body)
