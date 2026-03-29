"""
extract.py - Main LLM extraction pipeline for freight forwarding pricing emails.

Usage:
    python extract.py                      # Uses v3 prompt (default)
    python extract.py --prompt v2          # Use specific prompt version
    python extract.py --limit 5            # Process first N emails only
    python extract.py --email EMAIL_007    # Process a single email by ID

Prerequisites:
    - Set GROQ_API_KEY in .env file (or environment variable)
    - pip install -r requirements.txt
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from groq import Groq, APITimeoutError, APIConnectionError, RateLimitError
from pydantic import ValidationError

from schemas import ShipmentExtraction, VALID_INCOTERMS
from prompts import build_prompt, ACTIVE_PROMPT_VERSION

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
EMAILS_PATH = BASE_DIR / "emails_input.json"
PORT_REF_PATH = BASE_DIR / "port_codes_reference.json"
OUTPUT_PATH = BASE_DIR / "output.json"

# Groq settings
# llama-3.1-8b-instant: 30,000 TPM, 30 RPM on free tier.
# Lean v3 prompt ~250 tokens -> well within TPM. But RPM = 30 req/min = 2s min.
# Use 4s to be safe (avoids burst 429s from consecutive fast requests).
GROQ_MODEL_PRIMARY = "llama-3.1-8b-instant"
GROQ_MODEL_FALLBACK = "llama-3.3-70b-versatile"
TEMPERATURE = 0
MAX_RETRIES = 5
RETRY_BASE_DELAY = 20.0  # seconds -- conservative wait on 429
INTER_REQUEST_DELAY = 4.0  # seconds between emails (4s * 50 = ~3.5min total)


# ---------------------------------------------------------------------------
# Port reference loading & lookup
# ---------------------------------------------------------------------------
def load_port_reference(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def build_port_index(port_ref: list[dict]) -> dict[str, list[dict]]:
    """
    Build a lookup index: normalized_name → list of {code, name} entries.
    Also indexes by code directly.
    """
    index: dict[str, list[dict]] = {}
    for entry in port_ref:
        key = entry["name"].strip().lower()
        index.setdefault(key, []).append(entry)
        # Also index by code
        code_key = entry["code"].strip().lower()
        index.setdefault(code_key, []).append(entry)
    return index


def lookup_port(
    port_mentioned: Optional[str],
    port_index: dict[str, list[dict]],
    port_ref: list[dict],
) -> tuple[Optional[str], Optional[str]]:
    """
    Given a port name/code as mentioned (possibly from LLM output),
    return (canonical_code, canonical_name) from the reference.

    Returns (None, None) if not found.
    """
    if not port_mentioned:
        return None, None

    # -----------------------------------------------------------------------
    # Abbreviation map: expand short codes before lookup
    # -----------------------------------------------------------------------
    ABBREV: dict[str, str] = {
        "sha": "Shanghai", "hkg": "Hong Kong", "hk": "Hong Kong",
        "maa": "Chennai", "blr": "Bangalore ICD", "hyd": "Hyderabad ICD",
        "sin": "Singapore", "yok": "Yokohama", "pus": "Busan",
        "jed": "Jeddah", "dam": "Dammam", "ruh": "Riyadh",
        "jbl": "Jebel Ali", "jbal": "Jebel Ali", "aejea": "Jebel Ali",
        "ham": "Hamburg", "hcm": "Ho Chi Minh", "sgn": "Ho Chi Minh",
        "sub": "Surabaya", "mnl": "Manila", "lax": "Los Angeles",
        "hou": "Houston", "lgb": "Long Beach", "cpt": "Cape Town",
        "kel": "Keelung", "khh": "Keelung", "lch": "Laem Chabang",
        "nsa": "Nhava Sheva", "nsh": "Nhava Sheva", "nsv": "Nhava Sheva",
        "gzg": "Guangzhou", "can": "Guangzhou", "szx": "Shenzhen",
        "cnszx": "Shenzhen", "cntxg": "Xingang", "mun": "Mundra ICD",
        "nsa": "Nhava Sheva", "jpukb": "Japan",
        # ICD variants
        "maa icd": "Chennai ICD", "blr icd": "Bangalore ICD",
        "hyd icd": "Hyderabad ICD", "icd bangalore": "Bangalore ICD",
        "icd whitefield": "ICD Whitefield", "icd mundra": "Mundra ICD",
        "nhava sheva": "Nhava Sheva",
    }

    query = port_mentioned.strip()
    query_lower = query.lower()

    # Expand abbreviation if it's a known short form
    if query_lower in ABBREV:
        query = ABBREV[query_lower]
        query_lower = query.lower()

    # 1. Direct exact match on code (5-letter UN/LOCODE)
    if re.match(r"^[A-Za-z]{5}$", query):
        code_upper = query.upper()
        matches = [e for e in port_ref if e["code"] == code_upper]
        if matches:
            return code_upper, matches[0]["name"]

    # 2. Exact case-insensitive name match
    if query_lower in port_index:
        entry = port_index[query_lower][0]
        return entry["code"], entry["name"]

    # 3. Partial match -- find entries where query is a substring of name or vice versa
    candidates = []
    for entry in port_ref:
        name_lower = entry["name"].lower()
        if query_lower in name_lower or name_lower in query_lower:
            candidates.append(entry)

    if candidates:
        # Prefer shorter names (more specific match)
        candidates.sort(key=lambda e: len(e["name"]))
        return candidates[0]["code"], candidates[0]["name"]

    return None, None


def resolve_canonical_name(
    code: str,
    context_name: Optional[str],
    port_ref: list[dict],
) -> str:
    """
    Given a resolved port code, pick the best canonical name from the reference
    that matches the context_name provided by the LLM.
    Falls back to the first entry for that code.
    """
    matching = [e for e in port_ref if e["code"] == code]
    if not matching:
        return context_name or code

    if context_name:
        ctx_lower = context_name.strip().lower()
        # Try to find the entry whose name best matches context
        for entry in matching:
            if entry["name"].lower() == ctx_lower:
                return entry["name"]
        # Partial match
        for entry in matching:
            if ctx_lower in entry["name"].lower() or entry["name"].lower() in ctx_lower:
                return entry["name"]

    # Default: first entry
    return matching[0]["name"]


# ---------------------------------------------------------------------------
# DG post-processing (deterministic override)
# ---------------------------------------------------------------------------
DG_POSITIVE_PATTERNS = [
    r"\bDG\b",
    r"\bdangerous\b",
    r"\bhazardous\b",
    r"\bIMO\b",
    r"\bIMDG\b",
    r"Class\s*\d",
    r"\bUN\s*\d{4}\b",
]
DG_NEGATIVE_PATTERNS = [
    r"non[-\s]?DG",
    r"non[-\s]?hazardous",
    r"not\s+dangerous",
    r"non[-\s]?dangerous",
]


def detect_dangerous_goods(subject: str, body: str) -> bool:
    """Deterministic DG detection overriding LLM output."""
    text = f"{subject} {body}"
    # Check negations first
    for pattern in DG_NEGATIVE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return False
    # Check positive indicators
    for pattern in DG_POSITIVE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


# ---------------------------------------------------------------------------
# Incoterm normalization
# ---------------------------------------------------------------------------
def normalize_incoterm(raw: Optional[str]) -> str:
    """Normalize incoterm to uppercase; return FOB if missing or invalid."""
    if not raw:
        return "FOB"
    normalized = raw.strip().upper()
    if normalized in VALID_INCOTERMS:
        return normalized
    # Try to extract a valid incoterm substring
    for term in VALID_INCOTERMS:
        if term in normalized:
            return term
    return "FOB"


# ---------------------------------------------------------------------------
# Product line derivation
# ---------------------------------------------------------------------------
def derive_product_line(
    origin_code: Optional[str],
    destination_code: Optional[str],
) -> Optional[str]:
    """
    Derive product line from port codes.
    India ports have UN/LOCODE starting with 'IN'.
    """
    if not origin_code or not destination_code:
        return None
    if destination_code.startswith("IN"):
        return "pl_sea_import_lcl"
    if origin_code.startswith("IN"):
        return "pl_sea_export_lcl"
    # Both non-India — should not occur per assessment rules but handle gracefully
    return None


# ---------------------------------------------------------------------------
# Weight/unit parsing helpers
# ---------------------------------------------------------------------------
def convert_weight(value: Optional[float], unit: Optional[str]) -> Optional[float]:
    """Convert weight to kg based on unit string from LLM.

    Supported units:
        kg / kgs  -- keep as-is
        lbs / lb / pounds -- multiply by 0.453592
        mt / tonnes / ton / t -- multiply by 1000
        rt (Revenue Tonne) -- multiply by 1000 (RT -> kg; CBM is handled separately)
    """
    if value is None:
        return None
    if not unit:
        return round(value, 2)
    unit_lower = unit.strip().lower()
    if unit_lower in ("lbs", "lb", "pounds"):
        return round(value * 0.453592, 2)
    if unit_lower in ("mt", "tonnes", "ton", "t"):
        return round(value * 1000, 2)
    if unit_lower == "rt":
        # Revenue Tonne: weight = RT × 1000 kg
        return round(value * 1000, 2)
    return round(value, 2)


# ---------------------------------------------------------------------------
# Groq API call with retry + exponential backoff
# ---------------------------------------------------------------------------
def call_groq(
    client: Groq,
    prompt: str,
    model: str,
    attempt: int = 0,
) -> str:
    """Call Groq API with retry logic. Returns raw response text."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
            max_tokens=512,
        )
        return response.choices[0].message.content or ""
    except RateLimitError as e:
        if attempt >= MAX_RETRIES:
            raise
        # For 429 rate limits, use longer fixed delays to let the TPM window reset
        # Groq free tier: ~14,400 tokens/min for llama-3.3-70b-versatile
        # Our prompt is ~2000 tokens, response ~200 tokens → ~11 req/min max
        delay = RETRY_BASE_DELAY * (attempt + 1)  # 15s, 30s, 45s, 60s, 75s
        log.warning(f"Rate limit (429). Waiting {delay:.0f}s before retry {attempt + 1}/{MAX_RETRIES}...")
        time.sleep(delay)
        return call_groq(client, prompt, model, attempt + 1)
    except (APITimeoutError, APIConnectionError) as e:
        if attempt >= MAX_RETRIES:
            raise
        delay = RETRY_BASE_DELAY * (2 ** attempt)
        log.warning(f"API error: {e}. Retrying in {delay:.1f}s... (attempt {attempt + 1}/{MAX_RETRIES})")
        time.sleep(delay)
        return call_groq(client, prompt, model, attempt + 1)


def parse_json_response(raw: str) -> dict:
    """Extract and parse JSON from LLM response text."""
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    # Find JSON object boundaries
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


# ---------------------------------------------------------------------------
# Main extraction for a single email
# ---------------------------------------------------------------------------
def extract_email(
    email: dict,
    client: Groq,
    port_index: dict,
    port_ref: list,
    prompt_version: str,
    model: str,
) -> ShipmentExtraction:
    """
    Extract structured shipment data from a single email.
    Returns a ShipmentExtraction (with null fields on failure).
    """
    email_id = email["id"]
    subject = email.get("subject", "")
    body = email.get("body", "")

    null_result = ShipmentExtraction(
        id=email_id,
        product_line=None,
        origin_port_code=None,
        origin_port_name=None,
        destination_port_code=None,
        destination_port_name=None,
        incoterm="FOB",
        cargo_weight_kg=None,
        cargo_cbm=None,
        is_dangerous=False,
    )

    try:
        prompt = build_prompt(subject, body, version=prompt_version)
        raw_response = call_groq(client, prompt, model)
        log.debug(f"[{email_id}] Raw response: {raw_response[:300]}")

        raw = parse_json_response(raw_response)

    except json.JSONDecodeError as e:
        log.error(f"[{email_id}] JSON parse error: {e}")
        return null_result
    except Exception as e:
        log.error(f"[{email_id}] API/extraction error: {e}")
        return null_result

    # ------------------------------------------------------------------
    # Resolve codes from port_mentioned strings returned by LLM
    # ------------------------------------------------------------------
    origin_mentioned = raw.get("origin_port_mentioned")
    dest_mentioned = raw.get("destination_port_mentioned")
    origin_code, origin_name = lookup_port(origin_mentioned, port_index, port_ref)
    dest_code, dest_name = lookup_port(dest_mentioned, port_index, port_ref)

    # ------------------------------------------------------------------
    # Post-processing: deterministic overrides
    # ------------------------------------------------------------------

    # 1. DG detection (deterministic override)
    is_dangerous = detect_dangerous_goods(subject, body)

    # 2. Incoterm normalization
    incoterm = normalize_incoterm(raw.get("incoterm"))

    # 3. Weight conversion
    weight_raw = raw.get("cargo_weight_kg")
    weight_unit = raw.get("weight_unit")
    cargo_weight_kg = convert_weight(weight_raw, weight_unit)

    # 4. CBM — for RT unit, cargo_cbm = RT value (same raw number as weight before conversion)
    cargo_cbm = raw.get("cargo_cbm")
    if weight_unit and weight_unit.strip().lower() == "rt" and weight_raw is not None:
        # RT: cbm equals the raw RT number (the LLM may or may not have set cargo_cbm)
        cargo_cbm = round(float(weight_raw), 2)
    elif cargo_cbm is not None:
        try:
            cargo_cbm = round(float(cargo_cbm), 2)
        except (TypeError, ValueError):
            cargo_cbm = None

    # 5. Product line derivation (always deterministic, overrides LLM)
    product_line = derive_product_line(origin_code, dest_code)

    # ------------------------------------------------------------------
    # Build validated output
    # ------------------------------------------------------------------
    try:
        result = ShipmentExtraction(
            id=email_id,
            product_line=product_line,
            origin_port_code=origin_code,
            origin_port_name=origin_name,
            destination_port_code=dest_code,
            destination_port_name=dest_name,
            incoterm=incoterm,
            cargo_weight_kg=cargo_weight_kg,
            cargo_cbm=cargo_cbm,
            is_dangerous=is_dangerous,
        )
    except ValidationError as e:
        log.error(f"[{email_id}] Validation error: {e}")
        return null_result

    return result


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Extract shipment data from freight emails.")
    parser.add_argument("--prompt", default=ACTIVE_PROMPT_VERSION,
                        choices=["v1", "v2", "v3"], help="Prompt version to use")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of emails to process (for testing)")
    parser.add_argument("--email", type=str, default=None,
                        help="Process only this email ID (e.g. EMAIL_007)")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH,
                        help="Output JSON path")
    parser.add_argument("--model", type=str, default=GROQ_MODEL_PRIMARY,
                        help="Groq model name")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate API key
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        log.error("GROQ_API_KEY not set. Add it to .env or export it as an environment variable.")
        sys.exit(1)

    # Load data
    log.info(f"Loading emails from {EMAILS_PATH}")
    with EMAILS_PATH.open(encoding="utf-8") as f:
        emails = json.load(f)

    log.info(f"Loading port reference from {PORT_REF_PATH}")
    port_ref = load_port_reference(PORT_REF_PATH)
    port_index = build_port_index(port_ref)

    # Filter emails
    if args.email:
        emails = [e for e in emails if e["id"] == args.email]
        if not emails:
            log.error(f"Email ID {args.email!r} not found.")
            sys.exit(1)
    if args.limit:
        emails = emails[: args.limit]

    log.info(f"Processing {len(emails)} emails with prompt={args.prompt}, model={args.model}")

    # Load existing results to allow resuming from a partial run
    existing_results: dict[str, dict] = {}
    if args.output.exists():
        try:
            with args.output.open(encoding="utf-8") as f:
                for item in json.load(f):
                    existing_results[item["id"]] = item
            log.info(f"  Resuming: {len(existing_results)} results already in {args.output}")
        except Exception:
            pass

    # Skip emails already processed
    emails_to_process = [
        e for e in emails if e["id"] not in existing_results
    ]
    log.info(f"  {len(emails_to_process)} emails left to process.")

    client = Groq(api_key=api_key)
    results: list[dict] = list(existing_results.values())

    for i, email in enumerate(emails_to_process, 1):
        email_id = email["id"]
        log.info(f"[{i}/{len(emails_to_process)}] Processing {email_id}...")

        result = extract_email(
            email=email,
            client=client,
            port_index=port_index,
            port_ref=port_ref,
            prompt_version=args.prompt,
            model=args.model,
        )
        results.append(result.model_dump())

        # Save incrementally after every email (crash-safe)
        sorted_results = sorted(results, key=lambda r: r["id"])
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(sorted_results, f, indent=2, ensure_ascii=False)

        # Paced delay between requests
        if i < len(emails_to_process):
            time.sleep(INTER_REQUEST_DELAY)

    # Write output
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    log.info(f"✅ Extraction complete. Results saved to {args.output}")
    log.info(f"   Run 'python evaluate.py' to check accuracy.")


if __name__ == "__main__":
    main()
