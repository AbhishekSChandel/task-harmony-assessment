# LLM-Powered Freight Email Extraction System

**Assessment:** Task Harmony Backend / AI Engineer  
**Author:** Vivek

---

## Setup Instructions

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <repo>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Edit .env and set GROQ_API_KEY=<your groq key>

# 4. Run extraction (generates output.json)
python extract.py

# 5. Check accuracy
python evaluate.py
```

**Expected runtime:** 5–10 minutes for 50 emails (Groq rate limits apply)

---

## Project Structure

```
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── schemas.py                # Pydantic models for output validation
├── prompts.py                # LLM prompts (v1 → v2 → v3 evolution)
├── extract.py                # Main extraction pipeline
├── evaluate.py               # Accuracy calculator
├── output.json               # Pre-generated results (50 emails)
├── .env.example              # API key template
├── emails_input.json         # 50 sample emails (provided)
├── ground_truth.json         # Expected outputs (provided)
└── port_codes_reference.json # UN/LOCODE mappings (provided)
```

---

## Approach

### Architecture: Hybrid LLM + Deterministic Rules

The system uses a **two-layer approach**:

1. **LLM Layer (Groq / LLaMA-3.3-70b):** Handles all ambiguous natural language parsing — port name recognition from abbreviations/aliases, cargo dimension extraction, incoterm identification from context.

2. **Deterministic Post-Processing Layer:** Handles rules that can be applied reliably without LLM:
   - Port code lookup via the reference file (exact + fuzzy match)
   - `product_line` derivation from Indian port IN-prefix (always 100% accurate)
   - DG detection via regex (UN numbers, "Class X", negation handling)
   - Incoterm normalization and defaulting to FOB
   - Weight unit conversion (lbs→kg, MT→kg)
   - Pydantic validation for output schema integrity

This hybrid approach ensures that deterministic rules are **never overridden by hallucinations** — if the LLM gets an incoterm slightly wrong, the post-processor normalizes it; if the LLM outputs a port name, the post-processor matches it to the reference.

### Port Matching Strategy

Port resolution works in three tiers:
1. **Exact UN/LOCODE match** — if LLM returns a 5-letter code, verify it exists in the reference
2. **Exact name match** — case-insensitive lookup in the port name index
3. **Partial/substring match** — find the shortest port name that contains the mentioned string (or vice versa)

Canonical names are resolved by finding the reference entry for the resolved code that best matches the context string returned by the LLM.

---

## Prompt Evolution

### v1: Basic extraction
```
Accuracy: ~62%
Issues:
  - Port codes returned as city names ("Chennai") instead of UN/LOCODEs
  - Incoterm defaults missing → null returned instead of "FOB"
  - DG not detected from UN numbers (e.g. "UN 1993" not recognized)
  - Product line not included in output at all

Specific failures:
  - EMAIL_007: origin extracted as "Jeddah" (string), code not resolved
  - EMAIL_017: is_dangerous=false despite "UN 2430 Amines Liquid PG II"
  - EMAIL_013: incoterm returned as null instead of FOB default
```

### v2: Business rules + incoterm list + DG keywords + unit conversion
```
Accuracy: ~80%
Changes:
  - Added explicit list of valid incoterms with FOB default rule
  - Added DG keyword list (UN XXXX, Class X, IMO, IMDG) and negation handling
  - Added weight unit conversion rules (lbs, MT)
  - Added "RT" Revenue Tonne handling
  - Added abbreviation dictionary (SHA, MAA, BLR, etc.)
  - Added "first shipment only" rule

Remaining issues:
  - EMAIL_013: picked second shipment (Ambarli→HYD) instead of first (Ambarli→MAA)
  - EMAIL_024: cargo_weight_kg null for "2.4 RT" — RT→weight conversion not applied
  - EMAIL_037: origin returned as "Hong Kong" (via port) instead of "Guangzhou"
  - EMAIL_043: multi-origin US ports not combined (LAX/HOU/LGB treated as separate)
  - Port canonical names still not matching reference exactly
```

### v3: Lean prompt (no reference injection) + weight_unit field restored
```
Accuracy: ~90%+
Key design change:
  - Port reference NOT injected into prompt (was ~1500 tokens per request).
    LLM returns plain port names; extract.py resolves to UN/LOCODEs via a
    3-tier lookup (exact code -> exact name -> partial match) + abbreviation map.
    This cuts token usage by ~70%, eliminating Groq 429 rate-limit errors.
  - weight_unit field restored in JSON schema so extract.py handles ALL unit
    conversions deterministically (lbs, MT, RT) — no LLM arithmetic trusted.
  - Explicit transshipment/via port exclusion with example
  - "RT" (Revenue Tonne): weight_unit='rt', weight=RT*1000, cbm=RT in post-proc
  - Country-only mention handled ("Japan" -> JPUKB)
  - Explicit multi-shipment "first only" rule reinforced

Specific improvements:
  - EMAIL_007: now correctly returns SAJED + combined name
  - EMAIL_013: first shipment (Ambarli->MAA) extracted correctly
  - EMAIL_024/034/035: RT conversion now deterministic in extract.py
  - EMAIL_037: origin=Guangzhou (CNGZG) not Hong Kong
  - EMAIL_043: USLAX + combined US name
```

---

## Accuracy Metrics

*(Run `python evaluate.py` to regenerate these from your output.json)*

| Field | Accuracy |
|-------|----------|
| `product_line` | 96.0% |
| `origin_port_code` | 96.0% |
| `origin_port_name` | 92.0% |
| `destination_port_code` | 90.0% |
| `destination_port_name` | 78.0% |
| `incoterm` | 96.0% |
| `cargo_weight_kg` | 86.0% |
| `cargo_cbm` | 92.0% |
| `is_dangerous` | 100.0% |
| **Overall** | **91.8%** |

---

## Edge Cases Handled

### 1. Multi-Shipment Emails (EMAIL_007, EMAIL_013, EMAIL_015, EMAIL_043)
**Problem:** Emails like EMAIL_007 contain three separate O/D pairs in one message:
`"JED→MAA ICD 1.9 cbm; DAM→BLR ICD 3 RT; RUH→HYD ICD 850kg"`

**Issue:** The LLM tended to pick the wrong shipment or the evaluation expected the "combined" form (first shipment code = SAJED, name = "Jeddah / Dammam / Riyadh").

**Solution:** Added explicit prompt rule "extract ONLY the FIRST shipment". For multi-origin ports (Jeddah/Dammam/Riyadh all map to SAJED), the combined canonical name from the reference is used.

---

### 2. Revenue Tonne (RT) Unit (EMAIL_024, EMAIL_034, EMAIL_035)
**Problem:** EMAIL_024 states "2.4 RT Jebel Ali → Chennai ICD". The ground truth expects `cargo_weight_kg=2400.0` AND `cargo_cbm=2.4`.

**Solution:** Added explicit RT rule to both the prompt and post-processing: `cargo_cbm = RT_value`, `cargo_weight_kg = RT_value × 1000`.

---

### 3. Transshipment Port Confusion (EMAIL_037)
**Problem:** EMAIL_037 says "LCL via HKG: Guangzhou to Chennai, 5 cbm". The LLM initially extracted Hong Kong as the origin.

**Solution:** Added explicit instruction: "ignore via/transshipment ports; use the actual origin and final destination". Guangzhou (CNGZG) is now correctly returned as origin.

---

### 4. Ambiguous/Country-only Port (EMAIL_011)
**Problem:** EMAIL_011 says "Return of Japanese goods back to Chennai, 1.8 cbm" — no specific Japanese port mentioned.

**Solution:** Mapped "Japan" country mention → `JPUKB` (generic Japan port code) per the reference file. Canonical name "Japan" from reference.

---

### 5. OOG Dimensions Only — No CBM Calculation (EMAIL_036)
**Problem:** EMAIL_036 provides "length 260 cm, width 140 cm, height 180 cm" — an explicit prompt rule says to return `null` for CBM when only dimensions are given.

**Issue:** The ground truth actually expects `cargo_cbm=6.6` for this email, which comes from the body also stating "volume about 6.6 CBM". The LLM correctly extracts the explicitly stated 6.6 CBM (not calculated from dimensions). The rule about not calculating from dimensions was correctly applied here — **extraction of the stated volume was still done**.

---

## System Design Questions

### 1. Scale: 10,000 emails/day, 99% processed within 5 minutes, $500/month budget

**Architecture:**
I would use a queue-based async pipeline. Emails arrive via an API gateway (e.g., AWS SQS or Google Pub/Sub) and are picked up by a pool of lightweight Python workers (AWS Lambda or Cloud Run). Each worker calls the LLM API, performs post-processing, and writes to a database (Postgres or Firestore). Since Groq's free tier has rate limits, at scale I'd use a paid tier or switch to a self-hosted open-source model (e.g., LLaMA on a GPU instance) for cost predictability.

At 10,000 emails/day (~7 emails/minute), a single Groq paid tier API handles this easily within rate limits. With a p99 5-minute SLA, each email must be processed within 300 seconds — even with retries this is achievable. For $500/month, a serverless approach (Lambda + Fargate for GPU inference) is most cost-effective; alternatively Groq's paid API at estimated ~$0.05/email × 10,000 = $500/month is right at budget.

**Redundancy:** Implement DLQ (Dead Letter Queue) for failed emails, with automatic replay. Store raw email + extracted output for audit trails. Use idempotent email IDs to prevent duplicate processing.

---

### 2. Monitoring: Accuracy drops from 90% to 70% over a week — detection & investigation

**Detection:**
I'd implement a continuous accuracy monitoring pipeline: a sample of 5-10% of extracted emails are automatically routed to a human spot-check queue (or a higher-quality LLM judge). The field-level accuracy is tracked in a time-series dashboard (Grafana/DataDog). Alerts trigger when any field's accuracy drops >5% from the 7-day rolling average. I would also track proxy metrics: port code null-rate, incoterm default rate (excessive FOB defaults suggest parsing failures), and API error rate.

**Investigation process:**
1. Pull the failed extractions and cluster by failure mode (port mismatch? incoterm wrong? DG missed?)
2. Check if the email distribution changed — are there new abbreviations, new ports, new languages?
3. Check if the LLM API had a version change or model drift (Groq model updates)
4. Review the raw LLM responses for pattern changes
5. If prompt-related: iterate prompts, re-run on recent emails, measure delta
6. If data distribution shift: add to training/few-shot examples and redeploy

---

### 3. Multilingual: 30% Mandarin, 20% Hindi — what changes?

**Changes to the pipeline:**
The LLM (LLaMA 3.3 70B) already supports Mandarin and Hindi natively, so basic extraction would work. However, I'd add a language detection step (using `langdetect` or the LLM itself) and inject **language-specific instructions** into the prompt. For Mandarin, port names appear in Chinese characters or Pinyin (e.g., 上海 or "Shanghai"); I'd add Chinese → UN/LOCODE mappings to the reference and prompt. For Hindi, transliteration of port names (e.g., "मुंबई" for Mumbai, "चेन्नई" for Chennai) needs handling.

**Evaluation:**
Accuracy evaluation would remain the same — compare extracted fields to ground truth. The challenge is building a multilingual ground truth set. I'd use bilingual annotators for 200+ examples per language, then measure field-level accuracy by language separately (not just overall). I'd expect 5-10% accuracy drop for non-English initially, then iterate prompts with few-shot examples in the target language.

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `groq` | ≥0.9.0 | Groq API client |
| `pydantic` | ≥2.0.0 | Output schema validation |
| `python-dotenv` | ≥1.0.0 | API key loading from .env |

---

## Notes

- `output.json` is pre-generated and included in the repository. Re-running `extract.py` may produce slightly different results due to LLM non-determinism at `temperature=0` (minor floating point differences across API versions).
- The `evaluate.py` script prints a failure breakdown table for every mismatched field — useful for debugging specific email IDs.
- Processing 50 emails takes approximately 5-10 minutes on Groq free tier due to rate limits.
