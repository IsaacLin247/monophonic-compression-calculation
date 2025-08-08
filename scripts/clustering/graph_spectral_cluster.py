#!/usr/bin/env python3
"""
spectral_cluster_single_column.py

Usage
-----
python spectral_cluster_single_column.py --col 5 \
       [--csv /path/to/distances.csv] [--k 3]

Arguments
---------
--col N       0-based column index of the distance you want to analyse.
--csv PATH    Path to the pair-wise-distance CSV (default: Tonnetz CSV).
--k   INT     Number of clusters for spectral clustering (default 3).
"""

from __future__ import annotations

import os
import csv
import sys
import argparse
from collections import Counter, defaultdict
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.cluster import SpectralClustering
from sklearn.manifold import SpectralEmbedding

# Allow very long CSV cells
csv.field_size_limit(sys.maxsize)

# --------------------------------------------------------------------------
# Project-specific paths and constants
# --------------------------------------------------------------------------

DEFAULT_CSV = (
    "/Users/noamshamir/Documents/musical_compression/"
    "data/processed/tonnetz.csv"
)
K = 3

KNOWN_FOLDERS = [
    "/Users/noamshamir/Documents/musical_compression/data/raw/irish folk",
    "/Users/noamshamir/Documents/musical_compression/data/raw/jazz_solos",
    "/Users/noamshamir/Documents/musical_compression/data/raw/MCCC",
]

# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------

def folder_name(fname: str) -> str:
    """Infer a coarse genre label from the file’s parent folder."""
    for folder in KNOWN_FOLDERS:
        if os.path.isfile(os.path.join(folder, fname)):
            base = os.path.basename(folder)
            return "classical" if base == "MCCC" else base
    return "[unknown]"


def load_column(csv_path: str, col: int) -> Tuple[List[str], np.ndarray, str]:
    """
    Read one distance column -> square distance matrix M (shape n×n).

    Returns
    -------
    files      list of file names in consistent order
    M          ndarray, symmetric distance matrix
    col_name   header string for the chosen column
    """
    pairs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if col >= len(header):
            raise IndexError(
                f"Column index {col} out of range (file has {len(header)} columns)"
            )
        col_name = header[col]
        for row in reader:
            a, b, d_str = row[0], row[1], row[col]
            try:
                d = float(d_str)
            except ValueError:
                continue
            pairs.append((a, b, d))

    files = sorted({f for a, b, _ in pairs for f in (a, b)})
    idx = {f: i for i, f in enumerate(files)}
    n = len(files)
    M = np.zeros((n, n), dtype=float)
    for a, b, d in pairs:
        i, j = idx[a], idx[b]
        M[i, j] = M[j, i] = d
    return files, M, col_name


def spectral_cluster(M: np.ndarray, k: int) -> np.ndarray:
    """Return cluster labels using spectral clustering on similarity 1 – M."""
    A = 1.0 - M
    A[A < 0] = 0  # clip numeric noise
    model = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=42,
    )
    return model.fit_predict(A)


def plot_embedding(
    M: np.ndarray, files: List[str], title: str, palette="tab10"
) -> None:
    """
    2-D spectral embedding scatter plot coloured by **true genre**.

    Points are coloured by the folder they originated from.
    """
    coords = SpectralEmbedding(
        n_components=2, affinity="precomputed", random_state=0
    ).fit_transform(1.0 - M)

    # map genre -> colour
    genres = [folder_name(f) for f in files]
    unique = sorted(set(genres))
    colour_idx = {g: i for i, g in enumerate(unique)}
    colours = [colour_idx[g] for g in genres]

    plt.figure(figsize=(6, 5))
    sc = plt.scatter(coords[:, 0], coords[:, 1], c=colours, cmap=palette, s=25)
    plt.title(title)
    plt.xticks([]), plt.yticks([])

    # custom legend mapping colours back to genre names
    handles = [
        Patch(
            color=plt.get_cmap(palette)(
                colour_idx[g] / max(1, len(unique) - 1)
            ),
            label=g,
        )
        for g in unique
    ]
    plt.legend(handles=handles, bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


def purity(labels: np.ndarray, files: List[str]) -> Tuple[float, dict[str, float]]:
    """
    Compute overall and per-genre purity.

    Purity = Σ_majority(cluster) / N  (overall)
    Per-genre purity = fraction of that genre that lands in its most common cluster.
    """
    genres = [folder_name(f) for f in files]
    total_per_genre = Counter(genres)

    # count genre occurrences inside each cluster
    cluster_counts = defaultdict(Counter)
    for lab, gen in zip(labels, genres):
        cluster_counts[lab][gen] += 1

    # overall purity
    overall_correct = sum(max(cnt.values()) for cnt in cluster_counts.values())
    overall_purity = overall_correct / len(files)

    # per-genre best cluster share
    genre_best = {}
    for lab, cnt in cluster_counts.items():
        for gen, num in cnt.items():
            score = num / total_per_genre[gen]
            if gen not in genre_best or score > genre_best[gen]:
                genre_best[gen] = score

    return overall_purity, genre_best


# --------------------------------------------------------------------------
# Main script
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Spectral clustering + purity report for one distance column"
    )
    parser.add_argument("--col", type=int, required=True, help="0-based column index")
    parser.add_argument(
        "--csv", type=str, default=DEFAULT_CSV, help="distance CSV (default Tonnetz)"
    )
    parser.add_argument("--k", type=int, default=K, help="number of clusters (default 3)")
    args = parser.parse_args()

    files, M, col_name = load_column(args.csv, args.col)
    print(f"Loaded {len(files)} files; analysing column {args.col} = '{col_name}'")

    labels = spectral_cluster(M, args.k)

    plot_embedding(M, files, f"Spectral embedding – {col_name}")

    overall, per_genre = purity(labels, files)
    print("\nPurity results")
    print(f"  Overall purity: {overall:.2%}")
    for g, p in per_genre.items():
        print(f"  {g}: {p:.2%}")


if __name__ == "__main__":
    main()