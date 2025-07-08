import pickle
from collections import defaultdict, Counter
import pandas as pd
import sys
import csv

csv.field_size_limit(sys.maxsize)

FEATURE_DUMP = "/Users/noamshamir/Documents/musical_compression/data/processed/feature_db.pkl"
DIST_CSV     = "/Users/noamshamir/Documents/musical_compression/data/processed/new_distances.csv"
OUTPUT_CSV   = "/Users/noamshamir/Documents/musical_compression/data/processed/predictions.csv"

def load_labels(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    if isinstance(data, tuple) and len(data) >= 2:
        _, labels, *_ = data
        return labels
    raise ValueError("Unexpected pickle format for labels")

def load_distances(path):
    distances = {}
    with open(path, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader, None)
        for s1, s2, d in reader:
            try:
                d = float(d)
            except ValueError:
                continue
            distances[(s1, s2)] = d
            distances[(s2, s1)] = d
    return distances

def compute_folder_sizes(labels):
    return Counter(labels.values())

def get_k_nearest(name, names, distances, k):
    dists = [
        (distances[(name, other)], other)
        for other in names
        if other != name and (name, other) in distances
    ]
    dists.sort(key=lambda x: x[0])
    return dists[:k]

def main():
    labels = load_labels(FEATURE_DUMP)
    distances = load_distances(DIST_CSV)
    names = list(labels.keys())
    folder_sizes = compute_folder_sizes(labels)

    max_k = min(len(names), 850)
    ks = list(range(1, max_k))

    plain_acc = {}
    norm_acc = {}
    dist_acc = {}
    dist_norm_acc = {}

    for k in ks:
        correct_plain = 0
        correct_norm = 0
        correct_dist = 0
        correct_dist_norm = 0
        total = 0

        for name in names:
            neighbors = get_k_nearest(name, names, distances, k)
            if not neighbors:
                continue
            total += 1

            true_label = labels[name]
            votes_plain = defaultdict(float)
            votes_norm = defaultdict(float)
            votes_dist = defaultdict(float)
            votes_dist_norm = defaultdict(float)

            for dist, other in neighbors:
                lbl = labels[other]
                w_dist = 1.0 / (dist + 1e-6)

                votes_plain[lbl] += 1.0

                denom = folder_sizes[lbl] - (1 if lbl == true_label else 0)
                if denom <= 0:
                    denom = 1

                votes_norm[lbl] += 1.0 / denom
                votes_dist[lbl] += w_dist
                votes_dist_norm[lbl] += w_dist / denom

            if max(votes_plain, key=votes_plain.get) == true_label:
                correct_plain += 1
            if max(votes_norm, key=votes_norm.get) == true_label:
                correct_norm += 1
            if max(votes_dist, key=votes_dist.get) == true_label:
                correct_dist += 1
            if max(votes_dist_norm, key=votes_dist_norm.get) == true_label:
                correct_dist_norm += 1

        plain_acc[k] = correct_plain / total
        norm_acc[k] = correct_norm / total
        dist_acc[k] = correct_dist / total
        dist_norm_acc[k] = correct_dist_norm / total

    rows = []
    for k in ks:
        rows.append({
            'k': k,
            'plain_acc': plain_acc[k],
            'norm_acc': norm_acc[k],
            'dist_acc': dist_acc[k],
            'dist_norm_acc': dist_norm_acc[k],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

if __name__ == "__main__":
    main()