#!/usr/bin/env python3
import os
import sys
import glob
import csv
from tqdm import tqdm
from extract_relative_features import main as extract_features
from lz_ncd import ncd

def collect_files():
    dirs = [
        '/Users/noamshamir/Documents/musical_compression/raw/irish folk',
        # '/Users/noamshamir/Documents/musical_compression/raw/flute_midis',
        '/Users/noamshamir/Documents/musical_compression/raw/jazz_solos',
        '/Users/noamshamir/Downloads/MCCC'
    ]
    files = []

    for d in tqdm(dirs, desc="Gathering Files"):
        files += glob.glob(f"{d}/*.mid")
        files += glob.glob(f"{d}/*.midi")
        files += glob.glob(f"{d}/*.abc")
        files += glob.glob(f"{d}/*.krn")
    return sorted(files)

def degrade_sequence(pitch_seq, rhythm_seq):
    durations = [1.0]
    for ratio in rhythm_seq[1:]:
        try:
            durations.append(durations[-1] * float(ratio))
        except:
            durations.append(durations[-1])
    measure_length = 4 * durations[0]
    degraded_pitches = []
    degraded_rhythms = []
    cumulative = 0.0
    if pitch_seq and rhythm_seq:
        degraded_pitches.append(pitch_seq[0])
        degraded_rhythms.append(rhythm_seq[0])
        cumulative = durations[0]
    next_boundary = measure_length
    for i in range(1, len(durations)):
        cumulative += durations[i]
        if cumulative >= next_boundary:
            degraded_pitches.append(pitch_seq[i])
            degraded_rhythms.append(rhythm_seq[i])
            next_boundary += measure_length
    return degraded_pitches, degraded_rhythms

def load_all_features(file_paths):
    feats = {}
    for fp in tqdm(file_paths, desc="Extracting features"):
        try:
            ext = os.path.splitext(fp)[1].lower()
            if ext in [".mid", ".midi"]:
                pitch_seq, rhythm_seq = extract_features(fp, "midi")
            elif ext == ".abc":
                pitch_seq, rhythm_seq = extract_features(fp, "abc")
            elif ext == ".krn":
                pitch_seq, rhythm_seq = extract_features(fp, "kern")
            else:
                continue
            deg_pitch, deg_rhythm = degrade_sequence(pitch_seq, rhythm_seq)
            feats[fp] = (pitch_seq, rhythm_seq, deg_pitch, deg_rhythm)
        except:
            continue
    return feats

def compute_pairwise(dist_dict, out_csv):
    files = list(dist_dict.keys())
    with open(out_csv, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "File1", "File2", 
            "D_original", "D_pitch_only", "D_rhythm_only", "D_degraded", 
            "DegScore_pitch", "DegScore_rhythm", "DegScore_degraded"
        ])
        for i in tqdm(range(len(files)), desc="Comparing files"):
            for j in tqdm(range(i + 1, len(files)), leave=False):
                try:
                    a, b = files[i], files[j]
                    seq1a, seq1b, seq1d_a, seq1d_b = dist_dict[a]
                    seq2a, seq2b, seq2d_a, seq2d_b = dist_dict[b]

                    inter1 = [x for pair in zip(seq1a, seq1b) for x in pair]
                    inter2 = [x for pair in zip(seq2a, seq2b) for x in pair]
                    d_orig = ncd(tuple(inter1), tuple(inter2))

                    d_pitch = ncd(tuple(seq1a), tuple(seq2a))
                    d_rhythm = ncd(tuple(seq1b), tuple(seq2b))

                    deg_inter1 = [x for pair in zip(seq1d_a, seq1d_b) for x in pair]
                    deg_inter2 = [x for pair in zip(seq2d_a, seq2d_b) for x in pair]
                    d_degraded = ncd(tuple(deg_inter1), tuple(deg_inter2))

                    deg_score_pitch = d_pitch - d_orig
                    deg_score_rhythm = d_rhythm - d_orig
                    deg_score_degraded = d_degraded - d_orig

                    writer.writerow([
                        os.path.basename(a),
                        os.path.basename(b),
                        f"{d_orig:.6f}",
                        f"{d_pitch:.6f}",
                        f"{d_rhythm:.6f}",
                        f"{d_degraded:.6f}",
                        f"{deg_score_pitch:.6f}",
                        f"{deg_score_rhythm:.6f}",
                        f"{deg_score_degraded:.6f}"
                    ])
                except:
                    continue

def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <output_csv>")
        sys.exit(1)
    out_csv = sys.argv[1]
    files = collect_files()
    if not files:
        sys.exit("No files found to process.")
    feats = load_all_features(files)
    if not feats:
        sys.exit("Failed to load features from files.")
    compute_pairwise(feats, out_csv)

if __name__ == "__main__":
    main()