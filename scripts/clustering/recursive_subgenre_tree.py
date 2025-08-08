#!/usr/bin/env python3
"""
recursive_subgenre_tree.py

Recursively clusters a collection of symbolic music files with spectral
clustering, then visualises the resulting tree.  The script now assumes that
the **first two columns in the CSV** hold the file names, independent of their
header strings.

Edit the constants below (CSV paths, distance column, etc.) as needed.
"""
from __future__ import annotations

import os, glob, sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Patch
from sklearn.cluster import SpectralClustering

# ---------------------------------------------------------------------------#
# User-editable constants
# ---------------------------------------------------------------------------#
CSV = "/Users/noamshamir/Documents/musical_compression/data/processed/new_distances.csv"
FLAT_DIR = "/Users/noamshamir/Documents/musical_compression/data/raw/jazz_solos"
SORTED_DIR = "/Users/noamshamir/Documents/musical_compression/data/classified/sorted_jazz_solos"
DIST_COL = "Distance"       # column in the CSV that contains distances

MAX_DEPTH   = 10
MIN_CLUSTER = 3
Y_SCALE     = 15
SPACING_X   = 0.6

# ---------------------------------------------------------------------------#
# Load and prepare the distance matrix
# ---------------------------------------------------------------------------#
sys.setrecursionlimit(10_000)

df = pd.read_csv(CSV)

# identify the first two columns as filename columns
file1_col, file2_col = df.columns[:2]

all_filenames = {os.path.basename(f) for f in glob.glob(os.path.join(FLAT_DIR, "*"))}
df = df[df[file1_col].isin(all_filenames) & df[file2_col].isin(all_filenames)]

all_files    = sorted(set(df[file1_col]) | set(df[file2_col]))
file_to_idx  = {f: i for i, f in enumerate(all_files)}
idx_to_file  = {i: f for f, i in file_to_idx.items()}
n            = len(all_files)

dist = np.ones((n, n), dtype=float)
for _, r in df.iterrows():
    i, j = file_to_idx[r[file1_col]], file_to_idx[r[file2_col]]
    dist[i, j] = dist[j, i] = float(r[DIST_COL])
np.fill_diagonal(dist, 0.0)
sim = 1.0 - dist

# ---------------------------------------------------------------------------#
# Composer and (sub)genre metadata
# ---------------------------------------------------------------------------#
file_to_composer: dict[str, str] = {}
for filepath in glob.glob(os.path.join(FLAT_DIR, "*")):
    fn = os.path.basename(filepath)
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("!!!COM:"):
                    file_to_composer[fn] = line.split("!!!COM:")[1].strip()
                    break
    except Exception:
        continue  # ignore unreadable files

file2genre: dict[str, str] = {}
for root, _, files in os.walk(SORTED_DIR):
    genre = os.path.relpath(root, SORTED_DIR).split(os.sep)[0].lower()
    for fn in files:
        if fn in all_filenames:
            file2genre[fn] = genre

def get_genre(idx: int) -> str:
    return file2genre.get(idx_to_file[idx], "unknown")

# optional genre-based similarity boost
BOOST = 1.0 / 100
for i in range(n):
    for j in range(i + 1, n):
        if get_genre(i) == get_genre(j) != "unknown":
            sim[i, j] = sim[j, i] = min(1.0, sim[i, j] + BOOST)

# ---------------------------------------------------------------------------#
# Recursive spectral clustering
# ---------------------------------------------------------------------------#
cluster_tree: dict[int, dict] = {}
parent: dict[int, int] = {}
node_id = 0

def recurse(indices: list[int], depth: int = 0) -> int:
    """Return the node_id of the (sub)cluster containing these indices."""
    global node_id
    if len(indices) <= MIN_CLUSTER or depth >= MAX_DEPTH:
        cid = node_id
        cluster_tree[cid] = {"type": "leaf", "indices": indices}
        node_id += 1
        return cid

    k = min(5, max(2, len(indices) // 5))
    sub_sim = sim[np.ix_(indices, indices)]
    try:
        labels = SpectralClustering(
            n_clusters=k,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=42,
        ).fit_predict(sub_sim)
    except Exception:
        # fall back to a leaf if clustering fails
        cid = node_id
        cluster_tree[cid] = {"type": "leaf", "indices": indices}
        node_id += 1
        return cid

    pid = node_id
    node_id += 1
    cluster_tree[pid] = {"type": "internal", "children": []}
    for lbl in sorted(set(labels)):
        grp   = [indices[i] for i, v in enumerate(labels) if v == lbl]
        child = recurse(grp, depth + 1)
        parent[child] = pid
        cluster_tree[pid]["children"].append(child)
    return pid

root = recurse(list(range(n)))

def get_leaf_nodes(node: int) -> list[int]:
    ent = cluster_tree[node]
    if ent["type"] == "leaf":
        return ent["indices"]
    out: list[int] = []
    for c in ent["children"]:
        out += get_leaf_nodes(c)
    return out

# ---------------------------------------------------------------------------#
# Diagnostics: composition of first-layer clusters
# ---------------------------------------------------------------------------#
print("\nComposition of first-layer clusters (by composer):\n")
overall_counts = Counter(file_to_composer.values())
if cluster_tree[root]["type"] == "internal":
    for child in cluster_tree[root]["children"]:
        leaves    = get_leaf_nodes(child)
        composers = [file_to_composer.get(idx_to_file[i], "Unknown") for i in leaves]
        ctr       = Counter(composers)
        total     = len(leaves)
        print(f"Cluster {child} ({total} songs):")
        for composer, cnt in ctr.items():
            overall = overall_counts.get(composer, 0)
            pct     = cnt / overall * 100 if overall else 0
            print(f"  • {composer:<25} {cnt:>3} song(s) — {pct:5.1f}% of their total ({overall})")
        print()
else:
    print("Only one leaf cluster was created — no subclusters to display.")

# ---------------------------------------------------------------------------#
# Tree layout for visualisation
# ---------------------------------------------------------------------------#
pos: dict[int, tuple[float, float, int]] = {}
_next_x = 0.0

def layout(node: int, depth: int = 0) -> list[float]:
    """Assign x/y positions recursively; returns list of x coords under this node."""
    global _next_x
    compression = 0.7
    ent = cluster_tree[node]

    if ent["type"] == "leaf":
        x = _next_x
        _next_x += SPACING_X
        y = -sum(Y_SCALE * (compression ** d) for d in range(1, depth + 1))
        pos[node] = (x, y, depth)
        return [x]

    xs: list[float] = []
    for c in ent["children"]:
        xs += layout(c, depth + 1)
    mid_x = sum(xs) / len(xs)
    y     = -sum(Y_SCALE * (compression ** d) for d in range(1, depth + 1))
    pos[node] = (mid_x, y, depth)
    return xs

layout(root)

# ---------------------------------------------------------------------------#
# Plot the dendrogram with pie-chart nodes
# ---------------------------------------------------------------------------#
fig, ax = plt.subplots(figsize=(14, 5))

# draw edges
for child, par in parent.items():
    x0, y0, _ = pos[par]
    x1, y1, _ = pos[child]
    ax.plot([x0, x1], [y0, y1], color="gray", lw=0.8)

# colour palette for genres
all_genres = [get_genre(i) for i in range(n)]
uniq_genres = sorted(set(all_genres))
cmap = plt.get_cmap("tab10", len(uniq_genres))
genre_color = {g: cmap(i) for i, g in enumerate(uniq_genres)}

# draw nodes
for node, (x, y, depth) in pos.items():
    leaves = get_leaf_nodes(node)
    cnt    = len(leaves)
    freq   = Counter(get_genre(i) for i in leaves)
    start_angle = 0.0
    radius = 0.5 + 0.2 * np.sqrt(cnt) - 0.1 * depth
    for genre, count in freq.items():
        frac  = count / cnt
        angle = frac * 360.0
        wedge = Wedge(
            center=(x, y),
            r=radius,
            theta1=start_angle,
            theta2=start_angle + angle,
            facecolor=genre_color.get(genre, "0.5"),
            edgecolor="black",
            lw=0.3,
            alpha=0.9,
        )
        ax.add_patch(wedge)
        start_angle += angle

ax.set_aspect("equal")
ax.set_axis_off()
plt.tight_layout(rect=[0, 0, 1, 0.93])

# legend
legend_handles = [
    Patch(facecolor=genre_color[g], edgecolor="black", label=g) for g in uniq_genres
]
ax.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.05),
    ncol=min(4, len(legend_handles)),
    frameon=False,
)

plt.show()