import io
import sys
from gspan_mining import gSpan


# -------------------------------------------------------------
# Extract DFS-code patterns from printed gSpan output
# -------------------------------------------------------------
def extract_patterns(output_text):
    patterns = []
    current = []

    for line in output_text.splitlines():
        line = line.strip()

        # Collect DFS-code lines
        if line.startswith("v ") or line.startswith("e "):
            current.append(line)

        # Support line ends one pattern
        elif line.startswith("Support"):
            if current:
                patterns.append("\n".join(current))
                current = []

    return patterns


# -------------------------------------------------------------
# Run gSpan, capture output, save patterns
# -------------------------------------------------------------
def run_gspan(min_support, min_vertices, max_vertices, outfile):
    print(f"\n=== Running gSpan: support={min_support}, "
          f"min_vertices={min_vertices}, max_vertices={max_vertices} ===")

    # Capture printed DFS codes
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()

    gs = gSpan(
        "mutag_gspan.txt",
        min_support=min_support,
        min_num_vertices=min_vertices,    # <-- we increase this
        max_num_vertices=max_vertices,    # <-- we allow richer patterns
        verbose=True,
        visualize=False,
        where=False,
    )

    gs.run()

    # Restore stdout
    sys.stdout = old_stdout

    raw_output = buffer.getvalue()

    # Extract patterns
    patterns = extract_patterns(raw_output)

    # Write patterns to file
    with open(outfile, "w") as f:
        for pid, p in enumerate(patterns):
            f.write(f"t # {pid}\n")
            f.write(p)
            f.write("\n\n")

    print(f"Saved {len(patterns)} patterns → {outfile}")


# -------------------------------------------------------------
# MUTAG has 188 graphs → compute support counts
# -------------------------------------------------------------
num_graphs = 188

support_levels = {
    "05": max(1, int(0.05 * num_graphs)),   # ~9
    "03": max(1, int(0.03 * num_graphs)),   # ~6
}

# -------------------------------------------------------------
# **FINAL SETTINGS**
# -------------------------------------------------------------
min_vertices = 4     # allow meaningful chemical structure
max_vertices = 6     # allow cycles and larger motifs

# -------------------------------------------------------------
# Run everything
# -------------------------------------------------------------
for tag, sup in support_levels.items():
    outfile = f"patterns_sup_{tag}.txt"
    run_gspan(sup, min_vertices, max_vertices, outfile)

print("\nDone mining patterns.")
