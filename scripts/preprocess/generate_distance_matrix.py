#!/usr/bin/env python3
import os
import sys
import glob
import csv
from extract_relative_features import main as extract_features
from lz_ncd import ncd

def collect_files():
    dirs = [
        '/Users/noamshamir/Documents/projects/noLZSS/data/songs/midi/irish folk',
        '/Users/noamshamir/Documents/projects/noLZSS/data/songs/midi/flute_midis',
        '/Users/noamshamir/Documents/projects/noLZSS/data/songs/midi/jazz_solos',
        '/Users/noamshamir/Downloads/MCCC'
    ]
    files = []
    for d in dirs:
        files += glob.glob(f"{d}/*.mid")
        files += glob.glob(f"{d}/*.midi")
        files += glob.glob(f"{d}/*.abc")
        files += glob.glob(f"{d}/*.krn")
    return sorted(files)

def load_all_features(file_paths):
    feats = {}
    for fp in file_paths:
        try:
            ext = os.path.splitext(fp)[1].lower()
            if ext in [".mid", ".midi"]:
                seq = extract_features(fp, "midi")
            elif ext == ".abc":
                seq = extract_features(fp, "abc")
            elif ext == ".krn":
                seq = extract_features(fp, "kern")
            else:
                continue
            feats[fp] = tuple(seq)
        except:
            continue
    return feats

def compute_pairwise(dist_dict, out_csv):
    files = list(dist_dict.keys())
    with open(out_csv, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["File1", "File2", "Distance"])
        for i in range(len(files)):
            for j in range(i + 1, len(files)):
                try:
                    a, b = files[i], files[j]
                    seq1a, seq1b = dist_dict[a]
                    seq2a, seq2b = dist_dict[b]
                    d = ncd(seq1a + seq1b, seq2a + seq2b)
                    writer.writerow([os.path.basename(a), os.path.basename(b), f"{d:.6f}"])
                except:
                    continue

def main():
    if len(sys.argv) != 3:
        sys.exit(1)
    _, _, out_csv = sys.argv
    files = collect_files()
    if not files:
        sys.exit(1)
    feats = load_all_features(files)
    if not feats:
        sys.exit(1)
    compute_pairwise(feats, out_csv)

if __name__ == "__main__":
    main()
    