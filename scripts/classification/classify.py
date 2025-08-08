import csv
import os
from collections import Counter
from tqdm import tqdm

CSV_PATH = "/Users/noamshamir/Documents/musical_compression/data/processed/rel_abs_dist.csv"

FOLDERS = {
    'irish folk': "/Users/noamshamir/Documents/musical_compression/data/raw/irish folk",
    'jazz_solos': "/Users/noamshamir/Documents/musical_compression/data/raw/jazz_solos",
    'MCCC': "/Users/noamshamir/Documents/musical_compression/data/raw/MCCC"
}

def main():
    # Load CSV header and all file pairs
    with open(CSV_PATH, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        all_files = set()
        for row in reader:
            all_files.add(row[0])
            all_files.add(row[1])
    all_files = sorted(all_files)

    # Map file names to their folder/genre and compute folder sizes
    file_to_genre = {}
    folder_sizes = {}
    for genre, path in FOLDERS.items():
        try:
            files_in_folder = [fn for fn in os.listdir(path) if os.path.isfile(os.path.join(path, fn))]
        except FileNotFoundError:
            files_in_folder = []
        folder_sizes[genre] = len(files_in_folder)
        for fn in files_in_folder:
            file_to_genre[fn] = genre

    # Define cumulative column index sets
    col_combinations = [
        [2, 3],              # rel_pitch_dist + rel_duration_dist
        [2, 3, 4],           # + rel_interlaced_dist
        [2, 3, 4, 5, 6],     # + abs_pitch_dist and abs_duration_dist
        [2, 3, 4, 5, 6, 7],  # + abs_interlaced_dist
    ]
    for col_idxs in col_combinations:
        metric = ", ".join(header[i] for i in col_idxs)
        print(f"Columns: {metric}")
        correct_total = 0
        total = 0
        correct_per_genre = Counter()
        total_per_genre = Counter()

        # Classify each song using weighted KNN with averaged distances
        for fn in tqdm(all_files, desc=f"Classifying files ({metric})", unit="file"):
            genre_true = file_to_genre.get(fn)
            if not genre_true:
                continue
            total += 1
            total_per_genre[genre_true] += 1

            # Gather averaged distance to all other files
            distances = []
            with open(CSV_PATH, newline='', encoding='utf-8') as f2:
                reader2 = csv.reader(f2)
                next(reader2)
                for row in reader2:
                    a, b = row[0], row[1]
                    if fn == a or fn == b:
                        other = b if fn == a else a
                        try:
                            dist = sum(float(row[i]) for i in col_idxs) / len(col_idxs)
                        except ValueError:
                            continue
                        distances.append((other, dist))

            # Weighted voting as before...
            votes = Counter()
            for other, dist in distances:
                if dist <= 0:
                    continue
                genre_other = file_to_genre.get(other)
                if not genre_other:
                    continue
                size = folder_sizes.get(genre_other, 1)
                if genre_other == genre_true:
                    size = max(size - 1, 1)
                weight = (1.0 / dist) / size
                votes[genre_other] += weight

            genre_pred = votes.most_common(1)[0][0] if votes else None
            if genre_pred == genre_true:
                correct_total += 1
                correct_per_genre[genre_true] += 1

        # Output accuracy results
        accuracy_overall = correct_total / total if total else 0
        print(f" Overall accuracy: {correct_total}/{total} = {accuracy_overall:.2%}")
        for genre in FOLDERS:
            tg = total_per_genre.get(genre, 0)
            cg = correct_per_genre.get(genre, 0)
            acc = cg / tg if tg else 0
            print(f"  {genre}: {cg}/{tg} = {acc:.2%}")
        print()

if __name__ == "__main__":
    main()