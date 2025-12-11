# DataScience Project 3


This project explores **two major families of graph classification methods**:

1. **Classic Machine Learning with Frequent Subgraph Mining (Q1)**
2. **Graph Neural Networks (GNNs) (Q2–Q4)**  
   - Model performance comparison  
   - Ablation studies  
   - Post-hoc explainability (GNNExplainer)

The dataset used throughout the project is **MUTAG**, a widely-used molecular graph dataset consisting of **188 chemical compounds**, each labeled as **mutagenic** or **non-mutagenic**.

This repository includes full implementations for all steps required in the assignment:  
data preparation, subgraph mining, feature engineering, training traditional ML models, training GNNs, performing ablation studies, and generating explainability metrics.

---

#  **Project Summary**

### **Q1 — Frequent Subgraph Mining + Classic ML**
- Convert MUTAG graphs into gSpan format  
- Mine subgraphs using **gSpan** at different minimum support thresholds  
- Convert mined subgraphs into feature vectors (pattern counts)  
- Train **SVM** and **Random Forest** classifiers  
- Perform ablation by comparing different support thresholds  
- Compute accuracy + F1-score

### **Q2 — Graph Neural Networks**
We train two GNN architectures:
- **GCN (Graph Convolutional Network)**
- **GIN (Graph Isomorphism Network)**

Experiments include:
- Effect of **number of layers**
- Effect of **hidden dimension**
- Accuracy, F1-score, and runtime for each model

### **Q3/Q4 — Explainability**
We apply:
- **GNNExplainer**  
- Compute:
  - **Fidelity+**
  - **Fidelity−**
  - **Sparsity**
  - **Runtime**
- Compare explainability with classic ML’s transparent subgraph features.

---

### Project Structure

1. Prepare MUTAG data
python prepare_mutag.py
2. Run Frequent Subgraph Mining
python q1_run_gspan.py
3. Train Classic ML Models
python q1_classic_ml.py
4. Train GNN Baselines
python gnn_mutag_basic.py
python gin_mutag_basic.py
5. Run Ablation Study
python q2_ablation_study.py
6. Run Explainability
python q4_explainability.py

#  Installation & Requirements

## **1. Create Environment**
```bash
python3 -m venv venv
source venv/bin/activate
Use the following commands to install required packages:


pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch_geometric
pip install gspan-mining
pip install scikit-learn
pip install matplotlib
pip install networkx
pip install numpy==1.26
