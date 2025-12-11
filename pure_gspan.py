

import itertools

class Graph:
    def __init__(self, gid):
        self.gid = gid
        self.vertices = {}
        self.edges = {}

    def add_vertex(self, vid, label):
        self.vertices[vid] = label

    def add_edge(self, u, v, label):
        self.edges.setdefault(u, []).append((v, label))
        self.edges.setdefault(v, []).append((u, label))


def read_gspan_format(filename):
    graphs = []
    current = None
    with open(filename) as f:
        for line in f:
            if line.startswith("t"):
                if current:
                    graphs.append(current)
                gid = int(line.split()[2])
                current = Graph(gid)
            elif line.startswith("v"):
                _, vid, lb = line.split()
                current.add_vertex(int(vid), int(lb))
            elif line.startswith("e"):
                _, u, v, lb = line.split()
                current.add_edge(int(u), int(v), int(lb))
        graphs.append(current)
    return graphs


def frequent_edges(graphs, min_support):
    counter = {}
    for g in graphs:
        seen = set()
        for u in g.edges:
            for v, lb in g.edges[u]:
                if u < v:
                    seen.add((g.vertices[u], g.vertices[v], lb))
        for item in seen:
            counter[item] = counter.get(item, 0) + 1

    freq = {k for k, v in counter.items() if v >= min_support}
    return freq


def write_patterns(patterns, outfile):
    with open(outfile, "w") as f:
        pid = 0
        for (u_lb, v_lb, e_lb) in patterns:
            f.write(f"t # {pid}\n")
            f.write(f"v 0 {u_lb}\n")
            f.write(f"v 1 {v_lb}\n")
            f.write(f"e 0 1 {e_lb}\n")
            pid += 1
