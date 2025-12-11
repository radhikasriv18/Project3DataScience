from torch_geometric.datasets import TUDataset


dataset = TUDataset(root="data/TUDataset", name="MUTAG")


out_file = "mutag_gspan.txt"
f = open(out_file, "w")

print(f"Exporting {len(dataset)} graphs to gSpan format...")

for idx, data in enumerate(dataset):
    f.write(f"t # {idx}\n")


    x = data.x.argmax(dim=1).tolist()

    for i, label in enumerate(x):
        f.write(f"v {i} {label}\n")

   
    edge_index = data.edge_index.t().tolist()
    seen = set()

    for u, v in edge_index:
        if (v, u) in seen:
            continue
        seen.add((u, v))
        f.write(f"e {u} {v} 1\n")  

f.close()
print(f"Saved to {out_file}")
