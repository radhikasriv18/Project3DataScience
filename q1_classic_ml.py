import re
import time
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.datasets import TUDataset


def load_patterns(file_path):
    patterns = []
    pattern = []
    with open(file_path) as f:
        for line in f:
            if line.startswith("t #"):
                if pattern:
                    patterns.append(pattern)
                pattern = []
            else:
                pattern.append(line.strip())
        if pattern:
            patterns.append(pattern)
    return patterns


def pattern_in_graph(pattern, graph_text):
    return all(line in graph_text for line in pattern)


def build_feature_matrix(patterns, graphs_text):
    X = np.zeros((len(graphs_text), len(patterns)))
    for i, g in enumerate(graphs_text):
        for j, p in enumerate(patterns):
            if pattern_in_graph(p, g):
                X[i, j] = 1
    return X


with open("mutag_gspan.txt") as f:
    graphs_raw = f.read().split("t # ")[1:]
    graphs_raw = ["t # " + g for g in graphs_raw]


dataset = TUDataset(root="data/TUDataset", name="MUTAG")
y = np.array([d.y.item() for d in dataset])

supports = [30, 20, 10]

for sup in supports:
    print(f"\n====== Evaluating ML models for min_support={sup}% ======")

  
    t0 = time.time()
    patterns = load_patterns(f"patterns_sup_{sup}.txt")
    t1 = time.time()
    print(f"Total patterns mined: {len(patterns)}")
    print(f"Pattern loading time: {t1 - t0:.4f}s")

    
    t2 = time.time()
    X = build_feature_matrix(patterns, graphs_raw)
    t3 = time.time()
    print(f"Feature matrix build time: {t3 - t2:.4f}s")

    X_train, X_test = X[:150], X[150:]
    y_train, y_test = y[:150], y[150:]

    
    t4 = time.time()
    svm = SVC(kernel="linear")
    svm.fit(X_train, y_train)
    pred_svm = svm.predict(X_test)
    t5 = time.time()
    print(f"SVM Accuracy: {accuracy_score(y_test, pred_svm):.3f}")
    print(f"SVM F1 Score: {f1_score(y_test, pred_svm):.3f}")
    print(f"SVM Runtime: {t5 - t4:.4f}s")

   
    t6 = time.time()
    rf = RandomForestClassifier(n_estimators=200)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    t7 = time.time()
    print(f"RF Accuracy: {accuracy_score(y_test, pred_rf):.3f}")
    print(f"RF F1 Score: {f1_score(y_test, pred_rf):.3f}")
    print(f"RF Runtime: {t7 - t6:.4f}s")

    print(f"TOTAL ML Pipeline Time: {(t7 - t0):.4f}s")
