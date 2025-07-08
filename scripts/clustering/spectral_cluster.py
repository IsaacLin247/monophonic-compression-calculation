import os
import sys
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import SpectralClustering
from sklearn.manifold import SpectralEmbedding
from collections import Counter

csv.field_size_limit(sys.maxsize)

K = 3

CSV_PATH = "/Users/noamshamir/Documents/musical_compression/data/processed/new_distances.csv"
KNOWN_FOLDERS = [
    "/Users/noamshamir/Documents/musical_compression/data/raw/flute_midis",
    "/Users/noamshamir/Documents/musical_compression/data/raw/irish folk",
    "/Users/noamshamir/Documents/musical_compression/data/raw/jazz_solos",
    "/Users/noamshamir/Documents/musical_compression/data/raw/MCCC"
]

def folder_name(filename):
    for folder in KNOWN_FOLDERS:
        candidate = os.path.join(folder, filename)
        if os.path.isfile(candidate):
            base = os.path.basename(folder)
            return "classical" if base == "MCCC" else base
    return "[unknown]"

def load_similarity_csv(path, genre_boost=0):
    pairs = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)
        for a, b, d in reader:
            pairs.append((a, b, float(d)))
    files = sorted({f for a, b, _ in pairs for f in (a, b)})
    idx = {f: i for i, f in enumerate(files)}
    n = len(files)
    M = np.zeros((n, n), dtype=float)
    for a, b, d in pairs:
        i, j = idx[a], idx[b]
        similarity = 1 - d
        if folder_name(a) == folder_name(b):
            similarity = min(similarity + genre_boost, 1.0)
        M[i, j] = M[j, i] = 1 - similarity
    np.fill_diagonal(M, 0.0)
    return files, M

def main():
    parser = argparse.ArgumentParser(
        description="Cluster MIDI/ABC songs based on distance matrix (flute_midis excluded).")
    args = parser.parse_args()

    files, M = load_similarity_csv(CSV_PATH)

    flute_names = {f for f in files if folder_name(f) == "flute_midis"}
    valid_idx = [i for i, f in enumerate(files) if f not in flute_names]
    files = [files[i] for i in valid_idx]
    M = M[np.ix_(valid_idx, valid_idx)]

    A = 1.0 - M
    clustering = SpectralClustering(n_clusters=K,
                                    affinity='precomputed',
                                    assign_labels='kmeans',
                                    random_state=42)
    labels = clustering.fit_predict(A)

    print(f"\nForced cluster count: k = {K}")

    for cluster_id in range(K):
        cluster_files = [f for f, l in zip(files, labels) if l == cluster_id]
        total = len(cluster_files)
        print(f"\nCluster {cluster_id} ({total} files):")
        for fn in cluster_files:
            print(f"  - {fn}")

    all_folder_totals = Counter(folder_name(f) for f in files)
    for cluster_id in range(K):
        cluster_files = [f for f, l in zip(files, labels) if l == cluster_id]
        total = len(cluster_files)
        folder_counts = Counter(folder_name(f) for f in cluster_files)
        print(f"\nCluster {cluster_id} folder breakdown:")
        for folder, count_in_cluster in folder_counts.items():
            total_in_folder = all_folder_totals[folder]
            pct_cluster = 100 * count_in_cluster / total
            pct_folder = 100 * count_in_cluster / total_in_folder
            print(f"  Folder [{folder}]: {count_in_cluster}"
                  f" ({pct_cluster:.1f}% of cluster, {pct_folder:.1f}% of folder)")

    embedder = SpectralEmbedding(n_components=2, affinity='precomputed')
    coords = embedder.fit_transform(A)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=labels,
                          cmap='tab10', s=50, edgecolors='black')
    handles = []
    for label in sorted(set(labels)):
        color = scatter.cmap(scatter.norm(label))
        handles.append(mpatches.Patch(color=color, label=f"Cluster {label}"))
    plt.legend(handles=handles, title="Clusters")
    plt.title(f"Spectral Clustering (k={K})")
    plt.xlabel("Embedding Dimension 1")
    plt.ylabel("Embedding Dimension 2")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()