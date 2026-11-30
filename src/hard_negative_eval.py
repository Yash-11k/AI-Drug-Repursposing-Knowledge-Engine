"""
Hard-Negative Benchmark Evaluation for GraphRx.

Provides an opt-in evaluation mode that samples harder drug-disease negatives
compared to the default uniform random negative sampling. This tests whether
the model can distinguish between true treatments and plausible-but-unobserved
drug-disease pairs.

Strategy:
  - Disease-matched: for each positive (drug, disease) in the test set,
    sample a negative (other_drug, same_disease) where other_drug is not known
    to treat/palliate that disease.
  - Degree-matched: bin drugs by degree in the training graph and sample
    replacement drugs from the same degree bin.
  - All known positive treatment/palliation pairs are excluded from negatives.
"""

import os
import sys
import json
import numpy as np
import torch
import joblib
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.transforms import RandomLinkSplit

# Ensure src/ is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import HeteroGraphSAGE
from node_mapping import load_node_mapping


def _build_degree_bins(train_edge_index, compound_indices, num_bins=10):
    """
    Compute degree bins for compound nodes in the training CpD graph.
    Returns: dict mapping compound_idx -> bin_id, and bin_id -> list of compound_indices.
    """
    src = train_edge_index[0].numpy()
    tgt = train_edge_index[1].numpy()

    degree = defaultdict(int)
    for s in src:
        if s in compound_indices:
            degree[s] += 1
    for t in tgt:
        if t in compound_indices:
            degree[t] += 1

    # Include zero-degree compounds
    for c in compound_indices:
        if c not in degree:
            degree[c] = 0

    # Create bins based on quantiles
    all_degrees = np.array([degree[c] for c in compound_indices])
    if len(all_degrees) == 0:
        return {}, {}

    bin_edges = np.percentile(all_degrees, np.linspace(0, 100, num_bins + 1))
    bin_edges = np.unique(bin_edges)  # Remove duplicate edges

    compound_to_bin = {}
    bin_to_compounds = defaultdict(list)

    for c in compound_indices:
        d = degree[c]
        b = int(np.searchsorted(bin_edges[1:], d, side='right'))
        b = min(b, len(bin_edges) - 2)
        compound_to_bin[c] = b
        bin_to_compounds[b].append(c)

    return compound_to_bin, dict(bin_to_compounds)


def run_hard_negative_benchmark(seed=42, results_dir="models"):
    """
    Run the hard-negative benchmark evaluation.

    Uses the same frozen trained GNN + XGBoost pipeline. Compares:
      1. Baseline: same held-out positives with uniform random negatives
      2. Hard: same held-out positives with disease-matched, degree-matched negatives

    Returns dict with evaluation results.
    """
    rng = np.random.RandomState(seed)
    device = torch.device('cpu')

    # --- Load artifacts ---
    processed_path = "data/processed_graph.pt"
    model_path = "models/best_gnn.pt"
    xgb_path = "models/xgb_model.joblib"
    emb_path = "models/gnn_embeddings.npy"

    for path, desc in [
        (processed_path, "Processed graph"),
        (model_path, "GNN checkpoint"),
        (xgb_path, "XGBoost model"),
        (emb_path, "GNN embeddings"),
    ]:
        if not os.path.exists(path):
            print(f"ERROR: {desc} not found at {path}")
            print("Run `python src/train.py` first to generate all artifacts.")
            return None

    print("Loading artifacts...")
    graph = torch.load(processed_path, weights_only=False)
    xgb_model = joblib.load(xgb_path)
    entity_emb = np.load(emb_path)
    mapping = load_node_mapping()

    # Verify dimensions
    assert entity_emb.shape[1] == xgb_model.n_features_in_, (
        f"Embedding dim {entity_emb.shape[1]} != XGBoost features {xgb_model.n_features_in_}"
    )

    # --- Reproduce train/test split ---
    transform = RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        is_undirected=True,
        edge_types=[('entity', 'CpD', 'entity')],
        rev_edge_types=[('entity', 'rev_CpD', 'entity')]
    )
    train_data, val_data, test_data = transform(graph)

    # --- Collect ALL known positive pairs across all splits ---
    all_positive_pairs = set()
    for split_data in [train_data, val_data, test_data]:
        ei = split_data['entity', 'CpD', 'entity'].edge_index.cpu()
        for i in range(ei.shape[1]):
            s, t = int(ei[0, i]), int(ei[1, i])
            all_positive_pairs.add((s, t))
            all_positive_pairs.add((t, s))  # undirected

    # Also exclude CtD (treats) edges
    if ('entity', 'CtD', 'entity') in graph.edge_types:
        ctd_ei = graph['entity', 'CtD', 'entity'].edge_index.cpu()
        for i in range(ctd_ei.shape[1]):
            s, t = int(ctd_ei[0, i]), int(ctd_ei[1, i])
            all_positive_pairs.add((s, t))
            all_positive_pairs.add((t, s))

    print(f"Total known positive pairs (CpD + CtD, bidirectional): {len(all_positive_pairs)}")

    # --- Get compound and disease indices ---
    compound_indices = set(mapping[mapping['kind'] == 'Compound']['idx'].values)
    disease_indices = set(mapping[mapping['kind'] == 'Disease']['idx'].values)

    # --- Test set positive edges ---
    test_ei = test_data['entity', 'CpD', 'entity'].edge_index.cpu()
    test_positives = []
    for i in range(test_ei.shape[1]):
        s, t = int(test_ei[0, i]), int(test_ei[1, i])
        # Determine which is compound, which is disease
        if s in compound_indices and t in disease_indices:
            test_positives.append((s, t))
        elif t in compound_indices and s in disease_indices:
            test_positives.append((t, s))
        else:
            # Both are generic 'entity' - keep original order
            test_positives.append((s, t))

    print(f"Test positive pairs: {len(test_positives)}")

    if len(test_positives) == 0:
        print("No test positives found. Cannot run benchmark.")
        return None

    # --- Build degree bins from training graph ---
    train_cpd_ei = train_data['entity', 'CpD', 'entity'].edge_index.cpu()
    compound_to_bin, bin_to_compounds = _build_degree_bins(
        train_cpd_ei, compound_indices
    )

    # --- Sample hard negatives ---
    # For each test positive (compound, disease), find another compound
    # from the same degree bin that does NOT have a known association with that disease
    hard_negatives = []
    matched_positives = []
    skipped = 0

    for drug_idx, disease_idx in test_positives:
        drug_bin = compound_to_bin.get(drug_idx)
        if drug_bin is None:
            skipped += 1
            continue

        candidates = bin_to_compounds.get(drug_bin, [])
        # Filter out candidates that have known associations with this disease
        valid = [
            c for c in candidates
            if c != drug_idx
            and (c, disease_idx) not in all_positive_pairs
            and (disease_idx, c) not in all_positive_pairs
        ]

        if not valid:
            # Relax: try all compounds not associated with this disease
            valid = [
                c for c in compound_indices
                if c != drug_idx
                and (c, disease_idx) not in all_positive_pairs
                and (disease_idx, c) not in all_positive_pairs
            ]
            if not valid:
                skipped += 1
                continue

        neg_drug = rng.choice(valid)
        hard_negatives.append((neg_drug, disease_idx))
        matched_positives.append((drug_idx, disease_idx))

    coverage = len(matched_positives) / max(len(test_positives), 1)
    print(f"Hard-negative coverage: {len(matched_positives)}/{len(test_positives)} "
          f"({coverage:.1%}), skipped: {skipped}")

    if len(matched_positives) == 0:
        print("No valid hard-negative pairs could be generated.")
        return None

    # Remove duplicate negatives
    seen_neg = set()
    deduped_neg = []
    deduped_pos = []
    for neg, pos in zip(hard_negatives, matched_positives):
        if neg not in seen_neg:
            seen_neg.add(neg)
            deduped_neg.append(neg)
            deduped_pos.append(pos)

    hard_negatives = deduped_neg
    matched_positives = deduped_pos
    print(f"After deduplication: {len(matched_positives)} pairs")

    # --- Feature construction (same Hadamard product as training) ---
    def build_features(pairs):
        pairs_arr = np.array(pairs)
        src_emb = entity_emb[pairs_arr[:, 0]]
        tgt_emb = entity_emb[pairs_arr[:, 1]]
        return src_emb * tgt_emb

    # Determine positive class column
    pos_class_idx = np.where(xgb_model.classes_ == 1)[0]
    if len(pos_class_idx) == 0:
        pos_class_idx = np.where(xgb_model.classes_ == 1.0)[0]
    pos_col = int(pos_class_idx[0]) if len(pos_class_idx) > 0 else 1

    # --- Evaluate: Hard negatives ---
    X_pos_hard = build_features(matched_positives)
    X_neg_hard = build_features(hard_negatives)
    X_hard = np.vstack([X_pos_hard, X_neg_hard])
    y_hard = np.hstack([np.ones(len(matched_positives)), np.zeros(len(hard_negatives))])

    preds_hard = xgb_model.predict_proba(X_hard)[:, pos_col]
    hard_auc = roc_auc_score(y_hard, preds_hard)
    hard_ap = average_precision_score(y_hard, preds_hard)

    # --- Evaluate: Baseline (same positives, uniform random negatives) ---
    baseline_negatives = []
    all_nodes_list = list(range(entity_emb.shape[0]))
    for drug_idx, disease_idx in matched_positives:
        while True:
            neg_node = rng.choice(all_nodes_list)
            if (drug_idx, neg_node) not in all_positive_pairs and (neg_node, drug_idx) not in all_positive_pairs:
                baseline_negatives.append((drug_idx, neg_node))
                break

    X_neg_base = build_features(baseline_negatives)
    X_base = np.vstack([X_pos_hard, X_neg_base])  # Same positives!
    y_base = np.hstack([np.ones(len(matched_positives)), np.zeros(len(baseline_negatives))])

    preds_base = xgb_model.predict_proba(X_base)[:, pos_col]
    base_auc = roc_auc_score(y_base, preds_base)
    base_ap = average_precision_score(y_base, preds_base)

    # --- Results ---
    results = {
        "seed": seed,
        "num_test_positives_total": len(test_positives),
        "num_matched_positives": len(matched_positives),
        "num_hard_negatives": len(hard_negatives),
        "coverage": round(coverage, 4),
        "degree_bins": len(bin_to_compounds),
        "neg_to_pos_ratio_hard": round(len(hard_negatives) / max(len(matched_positives), 1), 2),
        "neg_to_pos_ratio_baseline": round(len(baseline_negatives) / max(len(matched_positives), 1), 2),
        "baseline_roc_auc": round(base_auc, 4),
        "baseline_avg_precision": round(base_ap, 4),
        "hard_negative_roc_auc": round(hard_auc, 4),
        "hard_negative_avg_precision": round(hard_ap, 4),
        "sampling_config": {
            "strategy": "disease_matched_degree_binned",
            "degree_bins": len(bin_to_compounds),
            "exclusions": "all_CpD_splits + all_CtD + duplicates",
            "relaxation": "fallback_to_all_compounds_if_bin_empty",
        },
        "description": (
            "Compares model performance on the same held-out positive pairs "
            "with two negative sampling strategies: (1) uniform random negatives "
            "(baseline) and (2) disease-matched, degree-binned hard negatives. "
            "Hard negatives sample replacement drugs from the same degree bin "
            "that have no known association with the target disease."
        ),
    }

    # Save results
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "hard_negative_benchmark.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("HARD-NEGATIVE BENCHMARK RESULTS")
    print("=" * 60)
    print(f"  Matched positive pairs:  {results['num_matched_positives']}")
    print(f"  Coverage:                {results['coverage']:.1%}")
    print(f"  Neg/Pos ratio:           {results['neg_to_pos_ratio_hard']}")
    print()
    print(f"  BASELINE (uniform random negatives):")
    print(f"    ROC-AUC:               {results['baseline_roc_auc']:.4f}")
    print(f"    Average Precision:     {results['baseline_avg_precision']:.4f}")
    print()
    print(f"  HARD NEGATIVES (disease-matched, degree-binned):")
    print(f"    ROC-AUC:               {results['hard_negative_roc_auc']:.4f}")
    print(f"    Average Precision:     {results['hard_negative_avg_precision']:.4f}")
    print()
    print(f"Results saved to {results_path}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_hard_negative_benchmark()
