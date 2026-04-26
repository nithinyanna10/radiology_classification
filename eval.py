"""
Offline evaluation script.

Usage:
    python eval.py                              # uses relevant_priors_public.json
    python eval.py --data path/to/eval.json
    python eval.py --verbose                    # show top FP/FN descriptions
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from classifier import predict_relevant, extract_study_groups


def run_eval(data_path: str, verbose: bool = False) -> None:
    with open(data_path) as f:
        data = json.load(f)

    truth_map = {
        (t["case_id"], t["study_id"]): t["is_relevant_to_current"]
        for t in data["truth"]
    }

    tp = fp = tn = fn = 0
    fp_priors: Counter = Counter()
    fn_priors: Counter = Counter()

    for case in data["cases"]:
        cid   = case["case_id"]
        cdesc = case["current_study"]["study_description"]
        cdate = case["current_study"].get("study_date", "")

        prior_inputs = [
            {
                "description":  p["study_description"],
                "study_date":   p.get("study_date", ""),
                "current_date": cdate,
            }
            for p in case["prior_studies"]
        ]
        preds = predict_relevant(cdesc, prior_inputs)

        for p, pred in zip(case["prior_studies"], preds):
            truth = truth_map.get((cid, p["study_id"]))
            if truth is None:
                continue
            desc = p["study_description"]
            if truth and pred:
                tp += 1
            elif truth and not pred:
                fn += 1
                fn_priors[desc] += 1
            elif not truth and pred:
                fp += 1
                fp_priors[desc] += 1
            else:
                tn += 1

    total     = tp + fp + tn + fn
    accuracy  = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"{'─'*52}")
    print(f"  Cases   : {len(data['cases']):,}")
    print(f"  Priors  : {total:,}")
    print(f"{'─'*52}")
    print(f"  Accuracy : {accuracy:.4%}  ({tp+tn}/{total})")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1       : {f1:.4f}")
    print(f"{'─'*52}")
    print(f"  TP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
    print(f"{'─'*52}")

    # Unknown-group stats
    unknown_total = sum(
        1 for case in data["cases"]
        for p in case["prior_studies"]
        if not extract_study_groups(p["study_description"])
    )
    print(f"  UNKNOWN groups (prior): {unknown_total:,}  ({unknown_total/total:.1%})")
    print(f"{'─'*52}")

    if verbose:
        print("\nTop 15 false-positive prior descriptions:")
        for desc, count in fp_priors.most_common(15):
            g = extract_study_groups(desc)
            print(f"  {count:3d}x  {g!s:35s}  {desc}")

        print("\nTop 15 false-negative prior descriptions:")
        for desc, count in fn_priors.most_common(15):
            g = extract_study_groups(desc)
            print(f"  {count:3d}x  {g!s:35s}  {desc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate classifier on labeled JSON split.")
    parser.add_argument("--data",    default="relevant_priors_public.json")
    parser.add_argument("--verbose", action="store_true", help="Show top FP/FN descriptions")
    args = parser.parse_args()
    run_eval(args.data, verbose=args.verbose)
