from pure_gspan import read_gspan_format, frequent_edges, write_patterns


supports = [0.3, 0.2, 0.1]


graphs = read_gspan_format("mutag_gspan.txt")
N = len(graphs)

print(f"Loaded {N} graphs")

for sup in supports:
    abs_sup = int(sup * N)
    print(f"\n=== Mining with support {sup} → abs {abs_sup} graphs ===")

    
    patterns = frequent_edges(graphs, abs_sup)

    outfile = f"patterns_sup_{int(sup*100)}.txt"
    write_patterns(patterns, outfile)

    print(f"Found {len(patterns)} patterns → saved to {outfile}")
