import pandas as pd
import numpy as np
import os, glob, sys
from sklearn.cluster import SpectralClustering
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Patch

sys.setrecursionlimit(10000)

CSV = "/Users/noamshamir/Documents/musical_compression/data/processed/new_distances.csv"
FLAT_DIR = "/Users/noamshamir/Documents/musical_compression/data/raw/MCCC"
SORTED_DIR = "/Users/noamshamir/Documents/musical_compression/data/classified/Classified_MCCC"
MAX_DEPTH = 10
MIN_CLUSTER = 3
Y_SCALE = 15
SPACING_X = 0.6

df = pd.read_csv(CSV)
all_filenames = {os.path.basename(f) for f in glob.glob(os.path.join(FLAT_DIR, "*"))}
df = df[df['File1'].isin(all_filenames) & df['File2'].isin(all_filenames)]

all_files = sorted(set(df['File1']) | set(df['File2']))
file_to_idx = {f: i for i, f in enumerate(all_files)}
idx_to_file = {i: f for f, i in file_to_idx.items()}
n = len(all_files)

dist = np.ones((n, n))
for _, r in df.iterrows():
    i, j = file_to_idx[r.File1], file_to_idx[r.File2]
    dist[i, j] = dist[j, i] = float(r.Distance)
np.fill_diagonal(dist, 0)
sim = 1 - dist

file_to_composer = {}
for filepath in glob.glob(os.path.join(FLAT_DIR, "*")):
    fn = os.path.basename(filepath)
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if line.startswith("!!!COM:"):
                    composer = line.split("!!!COM:")[1].strip()
                    file_to_composer[fn] = composer
                    break
    except:
        continue

file2genre = {}
for root, _, files in os.walk(SORTED_DIR):
    genre = os.path.relpath(root, SORTED_DIR).split(os.sep)[0].lower()
    for fn in files:
        if fn in all_filenames:
            file2genre[fn] = genre

def get_genre(idx):
    return file2genre.get(idx_to_file[idx], "unknown")

z = lambda u,v: sim.__setitem__((u,v), min(1, sim[u,v]+(1/20))) or sim.__setitem__((v,u), sim[u,v])
a = [get_genre(k) for k in range(n)]
[ z(i,j) for i in range(n) for j in range(i+1,n) if (a[i]==a[j])*(a[i]!="unknown") ]
        
cluster_tree = {}
parent = {}
node_id = 0

def recurse(indices, depth=0):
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
            affinity='precomputed',
            assign_labels='kmeans',
            random_state=42
        ).fit_predict(sub_sim)
    except:
        cid = node_id
        cluster_tree[cid] = {"type": "leaf", "indices": indices}
        node_id += 1
        return cid
    pid = node_id
    node_id += 1
    cluster_tree[pid] = {"type": "internal", "children": []}
    for lbl in sorted(set(labels)):
        grp = [indices[i] for i, v in enumerate(labels) if v == lbl]
        child = recurse(grp, depth+1)
        parent[child] = pid
        cluster_tree[pid]["children"].append(child)
    return pid

root = recurse(list(range(n)))

def get_leaf_nodes(node):
    ent = cluster_tree[node]
    if ent["type"] == "leaf":
        return ent["indices"]
    out = []
    for c in ent["children"]:
        out += get_leaf_nodes(c)
    return out

print("\nComposition of first‐layer clusters (by composer):\n")
overall_counts = Counter(file_to_composer.values())
if cluster_tree[root]["type"] == "internal":
    for child in cluster_tree[root]["children"]:
        leaves = get_leaf_nodes(child)
        composers = [ file_to_composer.get(idx_to_file[i], "Unknown") for i in leaves ]
        ctr = Counter(composers)
        total = len(leaves)
        print(f"Cluster {child} ({total} songs):")
        for composer, cnt in ctr.items():
            overall = overall_counts.get(composer, 0)
            pct = cnt / overall * 100 if overall else 0
            print(f"  • {composer:<25} {cnt:>3} song(s) — {pct:5.1f}% of their total ({overall})")
        print()
else:
    print("Only one leaf cluster was created — no subclusters to display.")

pos = {}
_next_x = 0

def layout(node, depth=0):
    global _next_x
    compression_factor = 0.7
    ent = cluster_tree[node]
    if ent["type"] == "leaf":
        x = _next_x
        _next_x += SPACING_X
        vertical_offset = sum(Y_SCALE * (compression_factor ** d) for d in range(1, depth + 1))
        pos[node] = (x, -vertical_offset, depth)
        return [x]
    xs = []
    for c in ent["children"]:
        xs += layout(c, depth + 1)
    mid = sum(xs) / len(xs)
    vertical_offset = sum(Y_SCALE * (compression_factor ** d) for d in range(1, depth + 1))
    pos[node] = (mid, -vertical_offset, depth)
    return xs

layout(root)

fig, ax = plt.subplots(figsize=(14, 14))

for c, pid in parent.items():
    x0, y0, _ = pos[pid]
    x1, y1, _ = pos[c]
    ax.plot([x0, x1], [y0, y1], color='gray', lw=0.8)

all_genres = [get_genre(i) for i in range(n)]
uniq = sorted(set(all_genres))
cmap = plt.get_cmap("tab10", len(uniq))
genre_color = {g: cmap(i) for i, g in enumerate(uniq)}

for node, (x, y, depth) in pos.items():
    leaves = get_leaf_nodes(node)
    cnt = len(leaves)
    freq = Counter(get_genre(i) for i in leaves)
    start = 0
    radius = 0.5 + 0.2 * np.sqrt(cnt) - 0.1 * depth
    for genre, count in freq.items():
        frac = count / cnt
        angle = frac * 360
        wedge = Wedge(center=(x, y), r=radius, theta1=start, theta2=start + angle,
                      facecolor=genre_color.get(genre, "0.5"),
                      edgecolor='black', lw=0.3, alpha=0.9)
        ax.add_patch(wedge)
        start += angle

ax.set_aspect('equal')
ax.set_axis_off()
plt.tight_layout(rect=[0, 0, 1, 0.93])
legend_handles = [
    Patch(facecolor=genre_color[g], edgecolor='black', label=g) for g in uniq
]
ax.legend(
    handles=legend_handles,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.05),
    ncol=min(4, len(legend_handles)),
    frameon=False
)
plt.show()