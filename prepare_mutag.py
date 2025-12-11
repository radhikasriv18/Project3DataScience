import torch
from datasets import load_dataset
from torch_geometric.data import Data

print("Loading MUTAG dataset...")
raw = load_dataset("graphs-datasets/MUTAG")["train"]
print("Graphs:", len(raw))

def convert_to_pyg(item):
    x = torch.tensor(item["node_feat"], dtype=torch.float)
    edge_index = torch.tensor(item["edge_index"], dtype=torch.long).t().contiguous()
    y = torch.tensor(item["y"][0], dtype=torch.long)

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y
    )

   
    allowed = {"x", "edge_index", "y"}

    for key in list(data.keys()):
        if key not in allowed:
            del data[key]

    return data
print("Converting graphs...")
pyg_data = [convert_to_pyg(item) for item in raw]

print("Saving...")
torch.save(pyg_data, "mutag_pyg.pt")
print("Saved!")

print("Example graph:", pyg_data[0])
print("Attributes:", pyg_data[0].keys)
