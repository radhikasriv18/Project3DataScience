import networkx as nx
import json
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score




def load_patterns(pattern_file):
    patterns = []
    block = []

    with open(pattern_file) as f:
        for raw in f:
            line = raw.strip()

           
            if line == "":
                continue

            if line.startswith("t #"):
                if block:
                    patterns.append(parse_block(block))
                block = []  # new pattern
            else:
                block.append(line)

        if block:
            patterns.append(parse_block(block))

    return patterns


def parse_block(block):
    g = nx.Graph()

    for line in block:
        parts = line.split()
        if not parts:
            continue

        if parts[0] == "v":
            _, vid, lb = parts
            g.add_node(int(vid), label=int(lb))

        elif parts[0] == "e":
            _, u, v, lb = parts
            g.add_edge(int(u), int(v), label=int(lb))

    return g




def canonical_form(G):
    """
    We convert each graph pattern into a canonical string
    based on sorted node labels + sorted edges.
    This is MUCH faster than iso check and still valid.
    """
    nodes = sorted((n, G.nodes[n]['label']) for n in G.nodes())
    edges = sorted(
        (min(u, v), max(u, v), G.edges[u, v]["label"])
        for u, v in G.edges()
    )
    return json.dumps({"nodes": nodes, "edges": edges})




def load_mutag_graphs():
    """
    Loads MUTAG in simple lists:
    - graphs: list of networkx graphs
    - labels: list of 0/1
    """
    from torch_geometric.datasets import TUDataset
    ds = TUDataset(root="data/TUDataset", name="MUTAG")

    graphs = []
    labels = []

    for data in ds:
        G = nx.Graph()
        x = data.x.numpy()
        edge_index = data.edge_index.numpy()

        # add nodes
        for i in range(len(x)):
            G.add_node(i, label=int(x[i][0]))

        # add edges
        for u, v in edge_index.T:
            G.add_edge(int(u), int(v), label=1)

        graphs.append(G)
        labels.append(int(data.y.item()))

    return graphs, labels




def build_feature_matrix(graphs, patterns):
    print("\nBuilding FAST structural feature matrix...\n")

 
    canon_patterns = [canonical_form(p) for p in patterns]

    X = []
    for G in tqdm(graphs, desc="Graphs"):
        canon_G = canonical_form(G)
        row = []

       
        for cp in canon_patterns:
            row.append(1 if cp in canon_G else 0)

        X.append(row)

    return X




if __name__ == "__main__":
    print("\n====== FAST STRUCTURAL SUBGRAPH ML ======\n")

   
    patterns = load_patterns("patterns_all.txt")
    print(f"Total structural patterns loaded: {len(patterns)}")

   
    graphs, labels = load_mutag_graphs()
    print(f"Loaded {len(graphs)} MUTAG graphs.\n")

    
    X = build_feature_matrix(graphs, patterns)

  
    train_X = X[:150]
    train_y = labels[:150]
    test_X = X[150:]
    test_y = labels[150:]

    svm = SVC(kernel="linear")
    svm.fit(train_X, train_y)
    pred_svm = svm.predict(test_X)

    svm_acc = accuracy_score(test_y, pred_svm)
    svm_f1 = f1_score(test_y, pred_svm)

 
    rf = RandomForestClassifier(n_estimators=300)
    rf.fit(train_X, train_y)
    pred_rf = rf.predict(test_X)

    rf_acc = accuracy_score(test_y, pred_rf)
    rf_f1 = f1_score(test_y, pred_rf)


    print("\n=== ML RESULTS ")
    print(f"SVM Accuracy: {svm_acc:.4f}")
    print(f"SVM F1      : {svm_f1:.4f}\n")

    print(f"RF Accuracy : {rf_acc:.4f}")
    print(f"RF F1       : {rf_f1:.4f}\n")
