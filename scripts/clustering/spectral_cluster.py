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

CSV_PATH = "/Users/noamshamir/Documents/musical_compression/data/processed/tonnetz.csv"
KNOWN_FOLDERS = [
    # "/Users/noamshamir/Documents/musical_compression/data/raw/flute_midis",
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

def load_similarity_csv(path, col_idx, genre_boost=0):
    pairs = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        column_name = header[col_idx]
        for row in reader:
            # if len(row) < 5:
            #     continue  # skip rows that don't have at least 5 columns
            a, b = row[0], row[1]
            d = float(row[col_idx])
            pairs.append((a, b, d))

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
    return files, M, column_name

def main():
    parser = argparse.ArgumentParser(
        description="Cluster MIDI/ABC songs based on distance matrix (flute_midis excluded).")
    args = parser.parse_args()

    col_indices = list(range(2, 8))  # columns 3 to 8
    Ms = {}
    col_names = {}
    files_full = None

    for col_idx in col_indices:
        files, M, column_name = load_similarity_csv(CSV_PATH, col_idx)
        if files_full is None:
            files_full = files
        Ms[col_idx] = M
        col_names[col_idx] = column_name
        print(f"Column name: {column_name}")
        # filter out flute files
        flute_names = {f for f in files if folder_name(f) == "flute_midis"}
        valid_idx = [i for i, f in enumerate(files) if f not in flute_names]
        files_loop = [files[i] for i in valid_idx]
        M_loop = M[np.ix_(valid_idx, valid_idx)]
        A = 1.0 - M_loop
        clustering = SpectralClustering(
            n_clusters=K,
            affinity='precomputed',
            assign_labels='kmeans',
            random_state=42
        )
        labels = clustering.fit_predict(A)
        # compute and print CFAS scores
        all_folder_totals = Counter(folder_name(f) for f in files_loop)
        best_cfas = {}
        for cid in range(K):
            cf_files = [f for f, l in zip(files_loop, labels) if l == cid]
            total_c = len(cf_files)
            counts = Counter(folder_name(f) for f in cf_files)
            for folder, cnt in counts.items():
                pct_c = cnt / total_c
                pct_f = cnt / all_folder_totals[folder]
                cfas = pct_c * pct_f
                if folder not in best_cfas or cfas > best_cfas[folder]:
                    best_cfas[folder] = cfas
        for folder, score in best_cfas.items():
            print(f"{folder}: {score:.4f}")
        print()  # blank line between runs

    # Cumulative average clustering over first N columns
    for i in range(2, len(col_indices) + 1):
        cumul_idxs = col_indices[:i]
        # average the distance matrices
        M_cumul = sum(Ms[idx] for idx in cumul_idxs) / len(cumul_idxs)
        print(f"Columns: {', '.join(col_names[idx] for idx in cumul_idxs)} (average)")
        # filter out flute files
        flute_names = {f for f in files_full if folder_name(f) == "flute_midis"}
        valid_idx = [j for j, f in enumerate(files_full) if f not in flute_names]
        files_loop = [files_full[j] for j in valid_idx]
        M_loop = M_cumul[np.ix_(valid_idx, valid_idx)]
        A = 1.0 - M_loop
        clustering = SpectralClustering(
            n_clusters=K,
            affinity='precomputed',
            assign_labels='kmeans',
            random_state=42
        )
        labels = clustering.fit_predict(A)
        # compute and print CFAS scores
        all_folder_totals = Counter(folder_name(f) for f in files_loop)
        best_cfas = {}
        for cid in range(K):
            cf_files = [f for f, l in zip(files_loop, labels) if l == cid]
            total_c = len(cf_files)
            counts = Counter(folder_name(f) for f in cf_files)
            for folder, cnt in counts.items():
                pct_c = cnt / total_c
                pct_f = cnt / all_folder_totals[folder]
                cfas = pct_c * pct_f
                if folder not in best_cfas or cfas > best_cfas[folder]:
                    best_cfas[folder] = cfas
        for folder, score in best_cfas.items():
            print(f"{folder}: {score:.4f}")
        print()  # blank line after cumulative run

if __name__ == "__main__":
    main()