import os
import csv
from collections import defaultdict
from tqdm import tqdm

# Directories for each genre
GENRE_DIRS = [
    '/Users/noamshamir/Documents/projects/noLZSS/data/songs/midi/irish folk',
    '/Users/noamshamir/Documents/projects/noLZSS/data/songs/midi/jazz_solos',
    '/Users/noamshamir/Downloads/MCCC'
]

def load_genre_mapping(dirs):
    genre_mapping = {}
    genre_sizes = {}
    for path in dirs:
        genre = os.path.basename(path).replace(' ', '_')
        files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
        genre_sizes[genre] = len(files)
        for f in files:
            genre_mapping[f] = genre
    return genre_mapping, genre_sizes


def load_distances(csv_path, metrics):
    """
    Load pairwise distances from a CSV using positional columns:
    - Column 0: first file name
    - Column 1: second file name
    - Columns 2 onward: one distance per metric, in the same order as metrics list
    """
    from collections import defaultdict

    distances = {metric: defaultdict(list) for metric in metrics}
    with open(csv_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # skip header row
        for row in reader:
            a = row[0]
            b = row[1]
            for idx, metric in enumerate(metrics):
                try:
                    dist = float(row[2 + idx])
                except (IndexError, ValueError):
                    continue
                distances[metric][a].append((b, dist))
                distances[metric][b].append((a, dist))
    return distances

def classify_and_report(distances, genre_mapping, genre_sizes, metrics):
    all_songs = list(genre_mapping.keys())
    for metric in metrics:
        print(f"\n=== Metric: {metric} ===")
        correct = 0
        per_genre = {g: {'total': 0, 'correct': 0} for g in genre_sizes}
        for song in tqdm(all_songs, desc=f"Classifying ({metric})", unit="song"):
            neighbors = distances[metric].get(song, [])
            # weighted votes
            votes = defaultdict(float)
            for nbr, dist in neighbors:
                if dist <= 0:
                    continue
                gen = genre_mapping.get(nbr)
                if not gen:
                    continue
                weight = (1.0 / dist) / genre_sizes.get(gen, 1)
                votes[gen] += weight
            predicted = max(votes.items(), key=lambda x: x[1])[0] if votes else None
            actual = genre_mapping[song]
            per_genre[actual]['total'] += 1
            if predicted == actual:
                correct += 1
                per_genre[actual]['correct'] += 1
        total = len(all_songs)
        overall_acc = correct / total if total else 0
        print(f"Overall accuracy: {overall_acc:.2%} ({correct}/{total})")
        for g, counts in per_genre.items():
            t = counts['total']
            acc = counts['correct'] / t if t else 0
            print(f"  {g}: {acc:.2%} ({counts['correct']}/{t})")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="k-NN genre classification from pairwise distances")
    parser.add_argument('csv_path', help='Path to the distances CSV file')
    args = parser.parse_args()

    # Load genre mapping and sizes
    genre_mapping, genre_sizes = load_genre_mapping(GENRE_DIRS)

    # Read header to get metrics (after second column)
    with open(args.csv_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        metrics = header[2:]

    # Load distances
    distances = load_distances(args.csv_path, metrics)

    # ------------------------------------------------------------------
    # Evaluate each metric for the single setting k = max_k
    # (skip the first two distance columns)
    # ------------------------------------------------------------------
    all_songs = list(genre_mapping.keys())
    max_k = len(all_songs) - 1  # largest possible k

    def evaluate_metric(metric_name, k):
        correct = 0
        per_genre = {g: {'total': 0, 'correct': 0} for g in genre_sizes}
        for song in tqdm(all_songs, desc=f"{metric_name}", unit="song"):
            nbrs = sorted(distances[metric_name].get(song, []), key=lambda x: x[1])[:k]
            votes = defaultdict(float)
            for nbr, dist in nbrs:
                if dist <= 0:
                    continue
                gen = genre_mapping.get(nbr)
                if not gen:
                    continue
                weight = (1.0 / dist) / genre_sizes.get(gen, 1)
                votes[gen] += weight
            predicted = max(votes.items(), key=lambda x: x[1])[0] if votes else None
            actual = genre_mapping[song]
            per_genre[actual]['total'] += 1
            if predicted == actual:
                correct += 1
                per_genre[actual]['correct'] += 1
        overall = correct / len(all_songs) if all_songs else 0
        return overall, per_genre

    print("\n=== Fixed‑k classification results (k = max) ===")
    for metric in metrics:      # evaluate every column starting at index 2
        overall_acc, per_genre_break = evaluate_metric(metric, max_k)
        print(f"\nMetric: {metric}")
        print(f"  Overall accuracy: {overall_acc:.2%}")
        for g, cnt in per_genre_break.items():
            total = cnt['total']
            acc = cnt['correct'] / total if total else 0
            print(f"    {g}: {acc:.2%} ({cnt['correct']}/{total})")

if __name__ == "__main__":
    main()