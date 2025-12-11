import torch
import torch.nn.functional as F
import numpy as np

from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool


from torch_geometric.explain import Explainer
from torch_geometric.explain.algorithm import GNNExplainer
from torch_geometric.explain.config import (
    ModelConfig, ModelMode, ModelTaskLevel, ModelReturnType
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


dataset = TUDataset(root="data/TUDataset", name="MUTAG").shuffle()

train_dataset = dataset[:150]
test_graph = dataset[150].to(device)   

train_loader = DataLoader(train_dataset, batch_size=32)

print(f"Train graphs: {len(train_dataset)}")
print(f"Test graph index: 150 | Nodes: {test_graph.num_nodes}")

label_names = {0: "non-mutagenic", 1: "mutagenic"}


class Net(torch.nn.Module):
    def __init__(self, in_channels, hidden, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.lin = torch.nn.Linear(hidden, out_channels)

    def forward(self, x, edge_index, batch):
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        h = global_mean_pool(h, batch)
        return self.lin(h)

model = Net(dataset.num_features, 16, dataset.num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


print("\nTraining model...\n")
model.train()

for epoch in range(1, 51):
    total_loss = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = F.cross_entropy(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if epoch % 10 == 0:
        print(f"Epoch {epoch} | Loss: {total_loss:.4f}")

print("Finished training.\n")


batch_test = torch.zeros(test_graph.num_nodes, dtype=torch.long, device=device)

model.eval()
with torch.no_grad():
    pred = model(test_graph.x, test_graph.edge_index, batch_test).argmax().item()

print("Predicted class:", label_names[pred])


explainer = Explainer(
    model=model,
    algorithm=GNNExplainer(epochs=200),
    explanation_type="phenomenon",
    node_mask_type=None,
    edge_mask_type="object",
    model_config=ModelConfig(
        mode=ModelMode.multiclass_classification,
        task_level=ModelTaskLevel.graph,
        return_type=ModelReturnType.raw,
    ),
)

explanation = explainer(
    test_graph.x,
    test_graph.edge_index,
    batch=batch_test,
    target=torch.tensor([pred], device=device),
)

edge_mask = explanation.edge_mask.cpu().numpy()
edge_index_np = test_graph.edge_index.cpu().numpy()


def fidelity_topk(model, data, mask, k_ratio=0.25):
    mask_t = torch.tensor(mask, dtype=torch.float32, device=device)
    num_edges = len(mask_t)
    k = max(5, int(num_edges * k_ratio))

    topk = torch.topk(mask_t, k).indices
    kept_edges = data.edge_index[:, topk]

    batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

    with torch.no_grad():
        orig = model(data.x, data.edge_index, batch).softmax(dim=-1)[0, pred]
        masked = model(data.x, kept_edges, batch).softmax(dim=-1)[0, pred]

    return float(orig - masked), float(masked - orig), 1 - k/num_edges


f_pos, f_neg, sparsity = fidelity_topk(model, test_graph, edge_mask)

print("\n=== GNNExplainer RESULTS (Held-out Graph: MUTAG[150]) ===")
print(f"Fidelity+ : {f_pos:.4f}")
print(f"Fidelity- : {f_neg:.4f}")
print(f"Sparsity  : {sparsity:.4f}")

print("\nTop important edges:")
top_edges = edge_mask.argsort()[-5:][::-1]
for ei in top_edges:
    u, v = edge_index_np[:, ei]
    print(f"  Edge {u}-{v} | weight={edge_mask[ei]:.4f}")
