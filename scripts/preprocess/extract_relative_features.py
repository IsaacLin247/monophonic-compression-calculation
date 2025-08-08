from fractions import Fraction
from mido import MidiFile
import re
import math

NOTE_TO_PC = {
    'C': 0, 'C#': 1, 'Db': 1,
    'D': 2, 'D#': 3, 'Eb': 3,
    'E': 4, 'Fb': 4, 'E#': 5,
    'F': 5, 'F#': 6, 'Gb': 6,
    'G': 7, 'G#': 8, 'Ab': 8,
    'A': 9, 'A#': 10, 'Bb': 10,
    'B': 11, 'Cb': 11
}

# ---------------------------------------------------------------------------
# New relative‑notation helpers
# ---------------------------------------------------------------------------

def _directional_pitch_tokens(intervals: list[int]) -> list[str]:
    """Return ['S'|'U'|'D'] tokens aligned with `intervals`."""
    tokens = ['S']  # first note has no previous reference
    for diff in intervals[1:]:
        if diff > 0:
            tokens.append('U')
        elif diff < 0:
            tokens.append('D')
        else:
            tokens.append('S')
    return tokens

def _directional_rhythm_tokens(ratios: list[Fraction]) -> list[str]:
    """Return ['E'|'L'|'S'] tokens (Equal/Longer/Shorter) aligned with `ratios`."""
    tokens = ['E']  # first duration ratio is by definition 1 (Equal)
    for r in ratios[1:]:
        if r > 1:
            tokens.append('L')
        elif r < 1:
            tokens.append('S')
        else:
            tokens.append('E')
    return tokens

def _log_pitch_tokens(intervals: list[int]) -> list[str]:
    """
    Log‑bucket pitch differences.
    U/D prefix for sign, magnitude = round(log2(|diff|+1)).
    0‑difference -> '0'.
    """
    tokens = ['0']
    for diff in intervals[1:]:
        if diff == 0:
            tokens.append('0')
            continue
        sign = 'U' if diff > 0 else 'D'
        mag = int(round(math.log2(abs(diff) + 1)))
        tokens.append(f'{sign}{mag}')
    return tokens

def _log_rhythm_tokens(ratios: list[Fraction]) -> list[str]:
    """
    Log‑bucket IOI ratios.
    L/S prefix for >1 or <1, magnitude = round(|log2(ratio)|).
    ratio==1 -> '0'.
    """
    tokens = ['0']
    for r in ratios[1:]:
        if r == 1:
            tokens.append('0')
            continue
        val = float(r)
        sign = 'L' if val > 1 else 'S'
        mag = int(round(abs(math.log2(val))))
        tokens.append(f'{sign}{mag}')
    return tokens


def get_key_pc(key_str):
    if key_str.endswith('m'):
        return NOTE_TO_PC.get(key_str[:-1])
    else:
        return NOTE_TO_PC.get(key_str)

def get_sorted_events(mid):
    events = []
    for track in mid.tracks:
        absolute_time = 0
        for msg in track:
            absolute_time += msg.time
            events.append((absolute_time, msg))
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            if events[i][0] > events[j][0]:
                events[i], events[j] = events[j], events[i]
    return events

def build_standard_durations():
    base_lengths = [
        Fraction(1, 1),
        Fraction(1, 2),
        Fraction(1, 4),
        Fraction(1, 8),
        Fraction(1, 16),
        Fraction(1, 32),
    ]
    candidates = set(base_lengths)
    for b in base_lengths:
        if b <= Fraction(1, 2):
            candidates.add(Fraction(3, 2) * b)
    for b in base_lengths:
        if b <= Fraction(1, 1):
            candidates.add(Fraction(2, 3) * b)
    return sorted(candidates)

def quantize_duration(raw_whole, standard_list):
    best = None
    best_diff = None
    for cand in standard_list:
        diff = abs(raw_whole - cand)
        if best is None or diff < best_diff or (diff == best_diff and cand < best):
            best = cand
            best_diff = diff
    return best

def midi(input_file):
    absolute_pitches = []
    mid = MidiFile(input_file)
    key_pc = None
    is_minor = False

    for track in mid.tracks:
        for msg in track:
            if msg.type == 'key_signature':
                key_pc = get_key_pc(msg.key)
                if msg.key.endswith('m'):
                    is_minor = True
                break
        if key_pc is not None:
            break

    events = get_sorted_events(mid)

    intervals = []
    raw_durations = []
    active_notes = {}
    prev_note_abs = None
    first_interval_done = False

    for timestamp, msg in events:
        if msg.type == 'note_on' and msg.velocity > 0:
            note_abs = msg.note
            note_pc = note_abs % 12
            if not first_interval_done:
                interval = (note_pc - key_pc) % 12 if key_pc is not None else 0
                first_interval_done = True
            else:
                interval = note_abs - prev_note_abs
            intervals.append(interval)
            absolute_pitches.append(note_abs)
            raw_durations.append(None)
            idx = len(intervals) - 1
            active_notes.setdefault(note_abs, []).append((timestamp, idx))
            prev_note_abs = note_abs
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            note_abs = msg.note
            if note_abs in active_notes and active_notes[note_abs]:
                on_time, idx = active_notes[note_abs].pop()
                duration_ticks = timestamp - on_time
                duration_beats = Fraction(duration_ticks, mid.ticks_per_beat)
                raw_durations[idx] = duration_beats

    standard_wholes = build_standard_durations()
    quantized_wholes = []
    for dur_beats in raw_durations:
        if dur_beats is None:
            quantized_wholes.append(None)
            continue
        raw_whole = dur_beats * Fraction(1, 4)
        best = quantize_duration(raw_whole, standard_wholes)
        quantized_wholes.append(best)

    ratios = []
    if quantized_wholes:
        ratios.append(Fraction(1, 1))
        prev = quantized_wholes[0]
        for curr in quantized_wholes[1:]:
            if prev is None or curr is None or prev == 0:
                ratios.append(Fraction(0, 1))
            else:
                ratios.append(curr / prev)
            prev = curr

    dir_pitch_tokens   = _directional_pitch_tokens(intervals)
    dir_rhythm_tokens  = _directional_rhythm_tokens(ratios)
    log_pitch_tokens   = _log_pitch_tokens(intervals)
    log_rhythm_tokens  = _log_rhythm_tokens(ratios)

    return (intervals,
            ratios,
            absolute_pitches,
            quantized_wholes,
            dir_pitch_tokens,
            dir_rhythm_tokens,
            log_pitch_tokens,
            log_rhythm_tokens)

def extract_abc_note_info(abc_string):
    lines = abc_string.splitlines()
    base_unit = None
    music_lines = []
    found_key = False

    for line in lines:
        l_match = re.match(r'^\s*L:\s*(\d+)\s*/\s*(\d+)', line)
        if l_match and base_unit is None:
            base_unit = Fraction(int(l_match.group(1)), int(l_match.group(2)))
        m_match = re.match(r'^\s*M:\s*\d+\s*/\s*(\d+)', line)
        if m_match and base_unit is None:
            base_unit = Fraction(1, int(m_match.group(1)))
        if found_key:
            music_lines.append(line)
        elif line.strip().startswith('K:'):
            found_key = True

    if base_unit is None:
        raise ValueError("No L: or M: found to determine base unit.")

    music_only = ' '.join(music_lines)
    no_chords = re.sub(r'"[^"]*"', '', music_only)

    note_pattern = r"([_=^]*[A-Ga-g][,']*)(\d+(?:/\d+)?|/\d+)?"
    matches = re.findall(note_pattern, no_chords)

    note_list = []
    duration_list = []
    for note, dur_str in matches:
        if dur_str == '':
            coefficient = Fraction(1)
        elif dur_str.startswith('/'):
            coefficient = Fraction(1, int(dur_str[1:]))
        elif '/' in dur_str:
            numerator, denominator = dur_str.split('/')
            coefficient = Fraction(int(numerator), int(denominator))
        else:
            coefficient = Fraction(int(dur_str))
        duration = base_unit * coefficient
        note_list.append(note)
        duration_list.append(duration)

    return note_list, duration_list

def get_note_value(note):
    accidental_shift = note.count("^") - note.count("_")
    note = note.lstrip("^=_")
    base_note = note[0].upper()
    octave_part = note[1:] if len(note) > 1 else ''
    base_octave = 5 if note[0].islower() else 4
    octave_shift = octave_part.count("'") - octave_part.count(',')
    midi_number = 12 * (base_octave + octave_shift) + NOTE_TO_PC[base_note] + accidental_shift
    return midi_number

def get_abc_differences(notes_arr):
    differences = [0]
    previous_note = notes_arr[0]
    for note in notes_arr[1:]:
        differences.append(get_note_value(note) - get_note_value(previous_note))
        previous_note = note
    return differences

def get_abc_ratios(duration_arr):
    ratios = [Fraction(1, 1)]
    previous_duration = duration_arr[0]
    for duration in duration_arr[1:]:
        ratios.append(duration / previous_duration)
        previous_duration = duration
    return ratios

def abc(input_txt):
    note_values, note_durations = extract_abc_note_info(input_txt)
    differences = get_abc_differences(note_values)
    ratios = get_abc_ratios(note_durations)
    absolute_pitches = [get_note_value(n) for n in note_values]
    absolute_durations = note_durations

    dir_pitch_tokens   = _directional_pitch_tokens(differences)
    dir_rhythm_tokens  = _directional_rhythm_tokens(ratios)
    log_pitch_tokens   = _log_pitch_tokens(differences)
    log_rhythm_tokens  = _log_rhythm_tokens(ratios)

    return (differences,
            ratios,
            absolute_pitches,
            absolute_durations,
            dir_pitch_tokens,
            dir_rhythm_tokens,
            log_pitch_tokens,
            log_rhythm_tokens)

def kern(input_txt):
    lines = input_txt.strip().splitlines()
    note_lines = [line for line in lines if not line.startswith('!') and not line.startswith('*')]
    notes = []
    durations = []
    for line in note_lines:
        tokens = line.strip().split('\t')
        for token in tokens:
            match = re.match(r'(\d+)?([a-gA-G]+[#n-]*)([\']*)', token)
            if match:
                dur_str = match.group(1)
                pitch = match.group(2)
                octave_mod = match.group(3)
                if dur_str:
                    duration = Fraction(1, int(dur_str))
                else:
                    duration = Fraction(1)
                if pitch:
                    pc = NOTE_TO_PC.get(pitch[0].upper(), 0)
                    octave = 4 + octave_mod.count("'") - octave_mod.count(",")
                    midi_val = 12 * octave + pc
                    notes.append(midi_val)
                    durations.append(duration)
    differences = [0] + [b - a for a, b in zip(notes, notes[1:])]
    ratios = [Fraction(1, 1)] + [b / a if a != 0 else Fraction(0) for a, b in zip(durations, durations[1:])]
    absolute_pitches = notes
    absolute_durations = durations

    dir_pitch_tokens   = _directional_pitch_tokens(differences)
    dir_rhythm_tokens  = _directional_rhythm_tokens(ratios)
    log_pitch_tokens   = _log_pitch_tokens(differences)
    log_rhythm_tokens  = _log_rhythm_tokens(ratios)

    return (differences,
            ratios,
            absolute_pitches,
            absolute_durations,
            dir_pitch_tokens,
            dir_rhythm_tokens,
            log_pitch_tokens,
            log_rhythm_tokens)

def main(input_file, input_type=None):
    if input_type is None:
        if input_file.endswith('.mid'):
            input_type = "midi"
        elif input_file.endswith('.abc'):
            input_type = "abc"
        elif input_file.endswith('.krn'):
            input_type = "kern"
        else:
            raise ValueError("Cannot auto-detect input type.")

    if input_type == "midi":
        return midi(input_file)
    elif input_type == "abc":
        with open(input_file, 'r') as f:
            return abc(f.read())
    elif input_type == "kern":
        with open(input_file, 'r') as f:
            return kern(f.read())
    else:
        raise ValueError("Unknown File Type")

def extract_relative_features(input_file, input_type=None):
    intervals, ratios, *_ , dir_pitch, dir_rhythm, log_pitch, log_rhythm = main(input_file, input_type)
    return intervals, ratios, dir_pitch, dir_rhythm, log_pitch, log_rhythm

def extract_absolute_features(input_file, input_type=None):
    _, _, absolute_pitches, absolute_durations, *_ = main(input_file, input_type)
    return absolute_pitches, absolute_durations
