def lz(input_data, reference=None):
    tokens = 0
    seen_sequences = {(): 0}
    counter = 1

    if reference:
        for i in range(len(reference)):
            for j in range(i, len(reference)):
                ref_seq = tuple(reference[i:(j+1)])
                if ref_seq not in seen_sequences:
                    seen_sequences[ref_seq] = counter
                    counter += 1

    output = []
    current_seq = ()

    for item in input_data:
        current_seq = current_seq + (item,)
        if current_seq not in seen_sequences:
            prefix = current_seq[:-1]
            new_item = current_seq[-1]
            output.append((seen_sequences[prefix], new_item))
            tokens += 1
            seen_sequences[current_seq] = counter
            counter += 1
            current_seq = ()

    if current_seq:
        prefix = current_seq[:-1]
        new_item = current_seq[-1]
        output.append((seen_sequences.get(prefix, 0), new_item))
        tokens += 1

    return tokens

def ncd(x, y):
    distance = (lz(x + y) - min(lz(x), lz(y)))/max(lz(x), lz(y))
    return distance

# def get_significant_shared_seqs(x, y):
#     sig = []
#     len_x, len_y = len(x), len(y)
#     for i in range(len_x):
#         for j in range(i + 1, len_x + 1):
#             subseq = x[i:j]
#             stripped = [c for c in subseq if c not in (1, 0)]
#             if len(stripped) <= 3:
#                 continue
#             if any(y[k:k + (j - i)] == subseq for k in range(len_y - (j - i) + 1)):
#                 sig.append(stripped)
#     return sig

# def sig_seq_distance(x, y):\
#     common = get_significant_shared_seqs(x, y)
#     if not common:
#         return 1.0  # no shared significant sequences → maximal distance
#     total_shared = sum(len(seq) for seq in common)
#     return total_shared / (len(x) + len(y))