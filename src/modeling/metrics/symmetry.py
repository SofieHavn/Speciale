import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def analyze_species_symmetry(cm, species_names, min_pair_errors=5, min_species_errors=5):
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    
    # Row-normalize; avoid division by zero for absent species
    P = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    np.fill_diagonal(P, 0.0)
    
    # 1. Global rate-based symmetry
    total_rate = P.sum()
    if total_rate == 0:
        global_sym = 1.0
    else:
        global_sym = 1.0 - np.abs(P - P.T).sum() / (2.0 * total_rate)
    
    # 2. Per-species symmetry and sink/source bias
    species_rows = []
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0.0)
    
    for i, name in enumerate(species_names):
        raw_errors = cm_off[i, :].sum() + cm_off[:, i].sum()
        denom = (P[i, :] + P[:, i]).sum()
        
        if raw_errors < min_species_errors or denom == 0:
            continue
            
        sym_i = 1.0 - np.abs(P[i, :] - P[:, i]).sum() / denom
        bias_i = (P[:, i] - P[i, :]).sum() / denom  # >0: sink, <0: source
        
        species_rows.append({
            "species": name,
            "support": int(row_sums[i, 0]),
            "raw_errors_involved": int(raw_errors),
            "symmetry": sym_i,
            "sink_source_bias": bias_i,
        })
        
    species_df = pd.DataFrame(species_rows, columns=[
        "species", "support", "raw_errors_involved", "symmetry", "sink_source_bias",
    ]).sort_values("symmetry")
    
    # 3. Pairwise symmetry
    pair_rows = []
    n = len(species_names)
    for i in range(n):
        for j in range(i + 1, n):
            raw_pair_errors = cm[i, j] + cm[j, i]
            denom = P[i, j] + P[j, i]
            if raw_pair_errors < min_pair_errors or denom == 0:
                continue
                
            sym_ij = 1.0 - abs(P[i, j] - P[j, i]) / denom
            pair_rows.append({
                "species_a": species_names[i],
                "species_b": species_names[j],
                "rate_a_to_b": P[i, j],
                "rate_b_to_a": P[j, i],
                "raw_errors": int(raw_pair_errors),
                "symmetry": sym_ij,
            })
            
    pairs_df = pd.DataFrame(pair_rows, columns=[
        "species_a", "species_b", "rate_a_to_b", "rate_b_to_a", "raw_errors", "symmetry",
    ]).sort_values("symmetry")
    
    return global_sym, species_df, pairs_df


def main():
    parser = argparse.ArgumentParser(
        description="Compute species symmetry from the confusion plot's predictions CSV."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-key", default="gbif_test")
    parser.add_argument("--min-pair-errors", type=int, default=5)
    parser.add_argument("--min-species-errors", type=int, default=5)
    args = parser.parse_args()

    if args.min_pair_errors < 0 or args.min_species_errors < 0:
        parser.error("error thresholds must be non-negative")

    df = pd.read_csv(args.predictions)
    required = {
        "true_class_id", "predicted_class_id", "true_species", "predicted_species",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Predictions CSV is empty")

    for column in ("true_class_id", "predicted_class_id"):
        values = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(values).all() or not (values % 1 == 0).all():
            raise ValueError(f"Invalid class IDs: {column}")
        df[column] = values.astype("int64")

    names = {}
    for prefix in ("true", "predicted"):
        names.update(
            df.dropna(subset=[f"{prefix}_species"])
            .set_index(f"{prefix}_class_id")[f"{prefix}_species"]
            .to_dict()
        )

    ids = np.union1d(df["true_class_id"], df["predicted_class_id"])
    counts = np.zeros((len(ids), len(ids)), dtype=np.int64)
    np.add.at(
        counts,
        (np.searchsorted(ids, df["true_class_id"]),
         np.searchsorted(ids, df["predicted_class_id"])),
        1,
    )
    global_sym, species_df, pairs_df = analyze_species_symmetry(
        counts,
        [names.get(class_id, str(class_id)) for class_id in ids],
        min_pair_errors=args.min_pair_errors,
        min_species_errors=args.min_species_errors,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / f"{args.dataset_key}_species_symmetry"
    pd.DataFrame([{"global_symmetry": global_sym}]).to_csv(
        f"{prefix}_global.csv", index=False
    )
    species_df.to_csv(f"{prefix}_per_species.csv", index=False)
    pairs_df = (
        pairs_df.assign(
            _max_directional_rate=pairs_df[["rate_a_to_b", "rate_b_to_a"]].max(axis=1)
        )
        .sort_values("_max_directional_rate", ascending=False, kind="mergesort")
        .drop(columns="_max_directional_rate")
    )
    pairs_df.to_csv(f"{prefix}_pairs.csv", index=False)
    print(f"Global symmetry: {global_sym:.6f}")
    print(f"Saved symmetry results: {prefix}_{{global,per_species,pairs}}.csv")


if __name__ == "__main__":
    main()