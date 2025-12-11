import time
import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.metrics import f1_score
from torch.nn import Linear, Sequential, ReLU

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

dataset = TUDataset(root="data/TUDataset", name="MUTAG")
print(f"Loaded MUTAG with {len(dataset)} graphs")

torch.manual_seed(42)
perm = torch.randperm(len(dataset))
train_idx = perm[:150]
test_idx = perm[150:]

train_dataset = dataset[train_idx]
test_dataset = dataset[test_idx]

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)



class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers, out_channels):
        super().__init__()

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))

        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

        self.lin = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.lin(x)


class GIN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers, out_channels):
        super().__init__()

        self.convs = torch.nn.ModuleList()

        nn1 = Sequential(Linear(in_channels, hidden_channels),
                         ReLU(),
                         Linear(hidden_channels, hidden_channels))
        self.convs.append(GINConv(nn1))

        for _ in range(num_layers - 1):
            nn_layer = Sequential(Linear(hidden_channels, hidden_channels),
                                  ReLU(),
                                  Linear(hidden_channels, hidden_channels))
            self.convs.append(GINConv(nn_layer))

        self.lin = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.lin(x)


def train_and_eval(model, name):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    start = time.time()

   
    for epoch in range(20):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = F.cross_entropy(out, batch.y)
            loss.backward()
            optimizer.step()

    train_time = time.time() - start

    model.eval()
    preds, labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            pred = out.argmax(dim=-1).cpu().tolist()
            true = batch.y.cpu().tolist()
            preds.extend(pred)
            labels.extend(true)

    acc = sum([p == l for p, l in zip(preds, labels)]) / len(labels)
    f1 = f1_score(labels, preds, average="macro")

    print(f"{name} | Acc={acc:.3f} | F1={f1:.3f} | Time={train_time:.2f}s")

    return acc, f1, train_time



results = []

hidden_dims = [32, 64, 128]
layers = [2, 3]

for h in hidden_dims:
    for L in layers:
        name = f"GCN_{L}L_h{h}"
        model = GCN(dataset.num_features, h, L, dataset.num_classes)
        acc, f1, t = train_and_eval(model, name)
        results.append((name, acc, f1, t))

for h in hidden_dims:
    for L in layers:
        name = f"GIN_{L}L_h{h}"
        model = GIN(dataset.num_features, h, L, dataset.num_classes)
        acc, f1, t = train_and_eval(model, name)
        results.append((name, acc, f1, t))



print("\n===== ABLATION SUMMARY =====")
print(f"{'Model':25s} | {'Acc':6s} | {'F1':6s} | Time")
print("-" * 50)

for name, acc, f1, t in results:
    print(f"{name:25s} | {acc:.3f}  | {f1:.3f} | {t:.2f}s")
