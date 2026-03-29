"""
evaluate.py - Accuracy calculator for shipment extraction results.

Usage:
    python evaluate.py
    python evaluate.py --output output.json --truth ground_truth.json

Comparison rules (per README):
  - String: case-insensitive, whitespace trimmed
  - Float:  exact match after rounding to 2 decimal places
  - Null:   null only equals null
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

# Ensure UTF-8 output on Windows terminals that default to cp1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# Fields evaluated (9 per email — "id" is excluded)
EVALUATED_FIELDS = [
    "product_line",
    "origin_port_code",
    "origin_port_name",
    "destination_port_code",
    "destination_port_name",
    "incoterm",
    "cargo_weight_kg",
    "cargo_cbm",
    "is_dangerous",
]

FLOAT_FIELDS = {"cargo_weight_kg", "cargo_cbm"}
BOOL_FIELDS = {"is_dangerous"}


def _normalize(value: Any, field: str) -> Any:
    """Normalize a field value for comparison."""
    if value is None:
        return None

    if field in FLOAT_FIELDS:
        try:
            return round(float(value), 2)
        except (TypeError, ValueError):
            return None

    if field in BOOL_FIELDS:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() == "true"
        return bool(value)

    # String fields: case-insensitive, trimmed
    return str(value).strip().lower()


def fields_match(predicted: Any, truth: Any, field: str) -> bool:
    """Return True if predicted equals truth for the given field."""
    p = _normalize(predicted, field)
    t = _normalize(truth, field)
    return p == t


def evaluate(output_path: Path, truth_path: Path) -> dict:
    """
    Compute per-field and overall accuracy.

    Returns a dict with keys:
        per_field_accuracy: {field: accuracy_pct}
        overall_accuracy: float
        total_emails: int
        total_fields: int
        total_correct: int
        per_email_results: list of per-email breakdown
    """
    with output_path.open(encoding="utf-8") as f:
        predictions = json.load(f)
    with truth_path.open(encoding="utf-8") as f:
        ground_truth = json.load(f)

    # Index ground truth by id
    truth_by_id = {item["id"]: item for item in ground_truth}

    field_correct = {field: 0 for field in EVALUATED_FIELDS}
    field_total = {field: 0 for field in EVALUATED_FIELDS}
    per_email_results = []

    for pred in predictions:
        email_id = pred.get("id", "UNKNOWN")
        truth = truth_by_id.get(email_id)
        if truth is None:
            print(f"  WARNING: No ground truth found for {email_id}", file=sys.stderr)
            continue

        email_result = {"id": email_id, "fields": {}}
        for field in EVALUATED_FIELDS:
            pred_val = pred.get(field)
            truth_val = truth.get(field)
            match = fields_match(pred_val, truth_val, field)
            field_correct[field] += int(match)
            field_total[field] += 1
            email_result["fields"][field] = {
                "predicted": pred_val,
                "truth": truth_val,
                "match": match,
            }
        per_email_results.append(email_result)

    total_correct = sum(field_correct.values())
    total_fields = sum(field_total.values())
    overall_accuracy = (total_correct / total_fields * 100) if total_fields > 0 else 0.0

    per_field_accuracy = {
        field: (field_correct[field] / field_total[field] * 100)
        if field_total[field] > 0 else 0.0
        for field in EVALUATED_FIELDS
    }

    return {
        "per_field_accuracy": per_field_accuracy,
        "overall_accuracy": overall_accuracy,
        "total_emails": len(per_email_results),
        "total_fields": total_fields,
        "total_correct": total_correct,
        "per_email_results": per_email_results,
    }


def print_report(results: dict) -> None:
    """Pretty-print accuracy metrics to console."""
    print("\n" + "=" * 55)
    print("  EXTRACTION ACCURACY REPORT")
    print("=" * 55)

    print(f"\n  Emails evaluated : {results['total_emails']}")
    print(f"  Total fields     : {results['total_fields']}")
    print(f"  Total correct    : {results['total_correct']}")

    print("\n  Per-field accuracy:")
    print("  " + "-" * 48)
    for field, acc in results["per_field_accuracy"].items():
        bar_len = int(acc / 100 * 20)
        bar = "#" * bar_len + "-" * (20 - bar_len)
        print(f"  {field:<25} {bar}  {acc:6.1f}%")

    overall = results["overall_accuracy"]
    print("\n  " + "-" * 48)
    print(f"  OVERALL ACCURACY          {overall:6.1f}%")

    # Rating
    if overall >= 90:
        rating = "✅ EXCEPTIONAL (90%+)"
    elif overall >= 80:
        rating = "✅ STRONG (80-89%)"
    elif overall >= 70:
        rating = "⚠️  ACCEPTABLE (70-79%)"
    else:
        rating = "❌ NEEDS IMPROVEMENT (<70%)"
    print(f"  Rating: {rating}")
    print("=" * 55 + "\n")

    # Print failures for debugging
    failures = []
    for email_result in results["per_email_results"]:
        for field, info in email_result["fields"].items():
            if not info["match"]:
                failures.append({
                    "id": email_result["id"],
                    "field": field,
                    "predicted": info["predicted"],
                    "truth": info["truth"],
                })

    if failures:
        print(f"  Failed fields ({len(failures)} total):")
        print("  " + "-" * 48)
        for f in failures:
            print(f"  {f['id']} | {f['field']:<25} | pred={f['predicted']!r:<20} | truth={f['truth']!r}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate shipment extraction accuracy.")
    parser.add_argument("--output", type=Path, default=Path("output.json"),
                        help="Path to predictions output.json")
    parser.add_argument("--truth", type=Path, default=Path("ground_truth.json"),
                        help="Path to ground_truth.json")
    parser.add_argument("--json", action="store_true",
                        help="Also dump full results as JSON to evaluate_results.json")
    args = parser.parse_args()

    if not args.output.exists():
        print(f"ERROR: Output file not found: {args.output}", file=sys.stderr)
        sys.exit(1)
    if not args.truth.exists():
        print(f"ERROR: Ground truth file not found: {args.truth}", file=sys.stderr)
        sys.exit(1)

    results = evaluate(args.output, args.truth)
    print_report(results)

    if args.json:
        out = Path("evaluate_results.json")
        # Remove per_email_results for clean JSON (optional)
        with out.open("w", encoding="utf-8") as f:
            json.dump({k: v for k, v in results.items() if k != "per_email_results"}, f, indent=2)
        print(f"  Saved summary to {out}\n")


if __name__ == "__main__":
    main()
