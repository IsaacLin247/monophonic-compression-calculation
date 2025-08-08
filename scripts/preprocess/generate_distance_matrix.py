import os, sys, glob, csv, gzip
from extract_relative_features import extract_relative_features
from lz_ncd import ncd as lz_ncd, lz as lz_tokens
from tqdm import tqdm
from itertools import zip_longest

# -------------------------
# File discovery
# -------------------------
def collect_files():
    roots = [
        '/Users/noamshamir/Documents/musical_compression/data/raw/irish folk',
        '/Users/noamshamir/Documents/musical_compression/data/raw/jazz_solos',
        '/Users/noamshamir/Documents/musical_compression/data/raw/MCCC',
    ]
    files = []
    for r in roots:
        files += glob.glob(f"{r}/*.mid") + glob.glob(f"{r}/*.midi")
        files += glob.glob(f"{r}/*.abc") + glob.glob(f"{r}/*.krn")
    return sorted(files)

# -------------------------
# Helpers
# -------------------------
def _as_tokens(seq):
    tokens = []
    for x in seq:
        if x is None:
            tokens.append("X")
        else:
            tokens.append(str(x))
    return tokens

def _interleave(a, b):
    fused = []
    for x, y in zip_longest(a, b, fillvalue="X"):
        fused.append(x)
        fused.append(y)
    return fused

def _encode_tokens(tokens):
    # Stable textual encoding for gzip; separator prevents token run-together.
    return ("|".join(tokens)).encode("utf-8")

def _gzip_size(data_bytes):
    # Return compressed size (bytes) using gzip (DEFLATE).
    return len(gzip.compress(data_bytes, compresslevel=9))

def ncd_gzip(bytes_a, bytes_b):
    Ca = _gzip_size(bytes_a)
    Cb = _gzip_size(bytes_b)
    Cab = _gzip_size(bytes_a + b"\x00" + bytes_b)
    m = max(Ca, Cb)
    if m == 0:
        return 0.0
    return (Cab - min(Ca, Cb)) / m

def _safe_div(a, b):
    return 0.0 if b == 0 else (a / b)

def lz_ref_symmetric_distance(tokens_a, tokens_b):
    """
    Symmetric 'reference' distance using the same LZ token counter:
      D_ref(a,b) = 0.5 * [ C(a|b)/C(a) + C(b|a)/C(b) ]
    where C(seq) ≈ lz_tokens(seq) and C(x|y) ≈ lz_tokens(x, reference=y)
    """
    tup_a = tuple(tokens_a)
    tup_b = tuple(tokens_b)

    Ca = lz_tokens(tup_a)
    Cb = lz_tokens(tup_b)
    Ca_by_b = lz_tokens(tup_a, reference=tup_b)
    Cb_by_a = lz_tokens(tup_b, reference=tup_a)

    d1 = _safe_div(Ca_by_b, Ca)
    d2 = _safe_div(Cb_by_a, Cb)
    return 0.5 * (d1 + d2)

# -------------------------
# Feature extraction
# -------------------------
def load_all_features(file_paths):
    """
    Extract ONLY the relative encodings we need:
      - rel_pitch (pitch-only)
      - rel_rhythm (rhythm-only)
      - rel_inter (interlaced pitch/rhythm)
    Store both token lists (for LZ-based metrics) and byte-encodings (for gzip NCD).
    """
    feats = {}
    for fp in tqdm(file_paths, desc="Extracting features"):
        try:
            ext = os.path.splitext(fp)[1].lower()
            if ext in (".mid", ".midi"):
                ftype = "midi"
            elif ext == ".abc":
                ftype = "abc"
            elif ext == ".krn":
                ftype = "kern"
            else:
                continue

            rel_int, rel_rat, dir_pitch, dir_rhythm, log_pitch, log_rhythm = \
                extract_relative_features(fp, ftype)

            rel_pitch_tok  = _as_tokens(rel_int)
            rel_rhythm_tok = _as_tokens(rel_rat)
            rel_inter_tok  = _interleave(rel_pitch_tok, rel_rhythm_tok)

            # Bytes for gzip-based NCD
            rel_pitch_bytes  = _encode_tokens(rel_pitch_tok)
            rel_rhythm_bytes = _encode_tokens(rel_rhythm_tok)
            rel_inter_bytes  = _encode_tokens(rel_inter_tok)

            feats[fp] = {
                # tokens for LZ-based metrics
                "rel_pitch_tok":  rel_pitch_tok,
                "rel_rhythm_tok": rel_rhythm_tok,
                "rel_inter_tok":  rel_inter_tok,
                # bytes for gzip-based NCD
                "rel_pitch_bytes":  rel_pitch_bytes,
                "rel_rhythm_bytes": rel_rhythm_bytes,
                "rel_inter_bytes":  rel_inter_bytes,
            }
        except Exception:
            # Skip files that fail to parse
            continue
    return feats

# -------------------------
# Distance computation
# -------------------------
def compute_distance_rows(feats):
    """
    Output CSV with columns:
      file1, file2,
      lz_inter, lz_rhythm, lz_pitch,         # current LZ NCD
      gz_inter, gz_rhythm, gz_pitch,         # classic gzip NCD
      lzref_inter, lzref_rhythm, lzref_pitch # LZ reference-based (symmetric NRC)
    """
    header = [
        "file1", "file2",
        "lz_inter", "lz_rhythm", "lz_pitch",
        "gz_inter", "gz_rhythm", "gz_pitch",
        # "lzref_inter", "lzref_rhythm", "lzref_pitch",
    ]
    rows = [header]
    files = list(feats.keys())

    for i in tqdm(range(len(files)), desc="Pair-wise distances"):
        a = files[i]
        for j in tqdm(range(i + 1, len(files)),
              desc="Pair-wise distances"):
            b = files[j]

            # ---------- LZ-based NCD (token tuples) ----------
            lz_inter  = lz_ncd(tuple(feats[a]["rel_inter_tok"]),  tuple(feats[b]["rel_inter_tok"]))
            lz_rhythm = lz_ncd(tuple(feats[a]["rel_rhythm_tok"]), tuple(feats[b]["rel_rhythm_tok"]))
            lz_pitch  = lz_ncd(tuple(feats[a]["rel_pitch_tok"]),  tuple(feats[b]["rel_pitch_tok"]))

            # ---------- GZip-based NCD (bytes) ----------
            gz_inter  = ncd_gzip(feats[a]["rel_inter_bytes"],  feats[b]["rel_inter_bytes"])
            gz_rhythm = ncd_gzip(feats[a]["rel_rhythm_bytes"], feats[b]["rel_rhythm_bytes"])
            gz_pitch  = ncd_gzip(feats[a]["rel_pitch_bytes"],  feats[b]["rel_pitch_bytes"])

            # ---------- LZ reference-based symmetric distance ----------
            # lzref_inter  = lz_ref_symmetric_distance(feats[a]["rel_inter_tok"],  feats[b]["rel_inter_tok"])
            # lzref_rhythm = lz_ref_symmetric_distance(feats[a]["rel_rhythm_tok"], feats[b]["rel_rhythm_tok"])
            # lzref_pitch  = lz_ref_symmetric_distance(feats[a]["rel_pitch_tok"],  feats[b]["rel_pitch_tok"])

            rows.append([
                os.path.basename(a),
                os.path.basename(b),
                f"{lz_inter:.6f}",
                f"{lz_rhythm:.6f}",
                f"{lz_pitch:.6f}",
                f"{gz_inter:.6f}",
                f"{gz_rhythm:.6f}",
                f"{gz_pitch:.6f}",
                # f"{lzref_inter:.6f}",
                # f"{lzref_rhythm:.6f}",
                # f"{lzref_pitch:.6f}",
            ])
    return rows

# -------------------------
# Write CSV
# -------------------------
def write_csv(rows, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"✅ Wrote {len(rows)-1} row(s) to {out_path}")

# -------------------------
# Main
# -------------------------
def main():
    files = collect_files()
    if not files:
        sys.exit("No files found.")

    feats = load_all_features(files)
    if not feats:
        sys.exit("No features extracted.")

    rows = compute_distance_rows(feats)
    write_csv(rows, "../../data/processed/compare_compressors.csv")

if __name__ == "__main__":
    main()