"""
Node mapping utilities for GraphRx.

Builds and loads the mapping between:
  - Hetionet IDs (e.g. 'Compound::DB00608')
  - Human-readable names (e.g. 'Chloroquine')
  - Internal integer indices used by the GNN embedding matrix

The mapping is derived deterministically from the same edge file and
ordering that graph_builder.py uses, ensuring row alignment with the
saved processed_graph.pt and trained model embeddings.
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
EDGE_FILE = os.path.join(DATA_DIR, "hetionet-v1.0-edges.sif.gz")
NODES_FILE = os.path.join(DATA_DIR, "hetionet-v1.0-nodes.tsv")
MAPPING_CSV = os.path.join(DATA_DIR, "node_mapping.csv")


def build_node_mapping(force=False):
    """
    Build node_mapping.csv from the Hetionet edge and node files.

    Columns: idx, hetionet_id, name, kind
      - idx:          integer index matching graph_builder.py's node_to_idx
      - hetionet_id:  original Hetionet ID like 'Compound::DB00608'
      - name:         human-readable name like 'Chloroquine'
      - kind:         node type like 'Compound', 'Disease', 'Gene', etc.

    Returns the DataFrame.
    """
    if os.path.exists(MAPPING_CSV) and not force:
        return pd.read_csv(MAPPING_CSV)

    if not os.path.exists(EDGE_FILE):
        raise FileNotFoundError(f"Edge file not found: {EDGE_FILE}")
    if not os.path.exists(NODES_FILE):
        raise FileNotFoundError(
            f"Nodes file not found: {NODES_FILE}\n"
            "Download it with:\n"
            "  python -c \"import urllib.request; "
            "urllib.request.urlretrieve("
            "'https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-nodes.tsv', "
            "'data/hetionet-v1.0-nodes.tsv')\""
        )

    # --- Reproduce exact ordering from graph_builder.py ---
    edges_df = pd.read_csv(EDGE_FILE, compression="gzip", sep="\t")
    all_nodes = pd.unique(pd.concat([edges_df["source"], edges_df["target"]]))
    # all_nodes is in the same order as pd.unique produces, matching graph_builder.py

    # --- Load human-readable names ---
    nodes_df = pd.read_csv(NODES_FILE, sep="\t")
    id_to_name = dict(zip(nodes_df["id"], nodes_df["name"]))
    id_to_kind = dict(zip(nodes_df["id"], nodes_df["kind"]))

    rows = []
    for idx, hetionet_id in enumerate(all_nodes):
        name = id_to_name.get(hetionet_id, hetionet_id)
        kind = id_to_kind.get(hetionet_id, hetionet_id.split("::")[0])
        rows.append(
            {"idx": idx, "hetionet_id": hetionet_id, "name": name, "kind": kind}
        )

    mapping_df = pd.DataFrame(rows)
    mapping_df.to_csv(MAPPING_CSV, index=False)
    print(f"Node mapping saved to {MAPPING_CSV} ({len(mapping_df)} nodes)")
    return mapping_df


def load_node_mapping():
    """Load or build the node mapping. Returns a DataFrame."""
    if os.path.exists(MAPPING_CSV):
        return pd.read_csv(MAPPING_CSV)
    return build_node_mapping()


def get_compounds(mapping_df=None):
    """Return DataFrame of Compound nodes: idx, hetionet_id, name."""
    if mapping_df is None:
        mapping_df = load_node_mapping()
    return mapping_df[mapping_df["kind"] == "Compound"].reset_index(drop=True)


def get_diseases(mapping_df=None):
    """Return DataFrame of Disease nodes: idx, hetionet_id, name."""
    if mapping_df is None:
        mapping_df = load_node_mapping()
    return mapping_df[mapping_df["kind"] == "Disease"].reset_index(drop=True)


def name_for_idx(idx, mapping_df=None):
    """Return '(name) [hetionet_id]' for a given internal index."""
    if mapping_df is None:
        mapping_df = load_node_mapping()
    row = mapping_df[mapping_df["idx"] == idx]
    if row.empty:
        return f"Entity #{idx}"
    r = row.iloc[0]
    return f"{r['name']} [{r['hetionet_id']}]"


def idx_for_hetionet_id(hetionet_id, mapping_df=None):
    """Return internal index for a Hetionet ID, or None."""
    if mapping_df is None:
        mapping_df = load_node_mapping()
    row = mapping_df[mapping_df["hetionet_id"] == hetionet_id]
    if row.empty:
        return None
    return int(row.iloc[0]["idx"])


if __name__ == "__main__":
    df = build_node_mapping(force=True)
    print(f"\nTotal nodes: {len(df)}")
    print(f"Compounds: {len(df[df['kind'] == 'Compound'])}")
    print(f"Diseases:  {len(df[df['kind'] == 'Disease'])}")
    print(f"Genes:     {len(df[df['kind'] == 'Gene'])}")
    print()

    # Verify alignment with processed_graph.pt
    import torch

    graph_path = os.path.join(DATA_DIR, "processed_graph.pt")
    if os.path.exists(graph_path):
        graph = torch.load(graph_path, weights_only=False)
        num_nodes = graph["entity"].x.shape[0]
        assert num_nodes == len(df), (
            f"Mismatch: graph has {num_nodes} nodes, mapping has {len(df)}"
        )
        print(f"✓ Mapping aligns with processed_graph.pt ({num_nodes} nodes)")
    else:
        print("processed_graph.pt not found, skipping alignment check")

    # Show demo pairs
    compounds = get_compounds(df)
    diseases = get_diseases(df)
    chloro = compounds[compounds["name"] == "Chloroquine"]
    malaria = diseases[diseases["name"] == "malaria"]
    print(f"\nChloroquine: idx={chloro.iloc[0]['idx']}" if not chloro.empty else "Chloroquine not found")
    print(f"malaria:     idx={malaria.iloc[0]['idx']}" if not malaria.empty else "malaria not found")
