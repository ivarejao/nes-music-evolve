import pretty_midi
import numpy as np
import numpy.random as rng

# Genom constraints and SPECIFICATIONS

def genome_to_midi(genome, step=STEP, velocity=15): # velocity must be between (0, 16]

    # General MIDI programs: 2 pulse leads, triangle-ish bass, noise (drums)
    METADATA_CHANNELS = {
        0: {"name": "p1", "program": 80, "is_drum": False},
        1: {"name": "p2", "program": 80, "is_drum": False},
        2: {"name": "tr", "program": 38, "is_drum": False},
        3: {"name": "no", "program": 121, "is_drum": True},
    }

    pm = pretty_midi.PrettyMIDI(initial_tempo=60 / step / 4)

    # Generate 
    for ch in range(genome.shape[0]):
        ch_metadata = METADATA_CHANNELS[ch]
        inst = pretty_midi.Instrument(
            program=ch_metadata["program"], is_drum=ch_metadata["is_drum"], name=ch_metadata["name"])
        t = 0
        for value, run in groupby(genome[ch]):
            length = len(list(run))
            if value != 0:
                inst.notes.append(pretty_midi.Note(
                    velocity=velocity,
                    pitch=int(value) - 1,
                    start=t * step,
                    end=(t + length) * step))
            t += length
        pm.instruments.append(inst)

    pm.time_signature_changes = pm.time_signatures = [
        pretty_midi.TimeSignature(4, 4, 0),
        pretty_midi.TimeSignature(4, 4, pm.get_end_time())
    ]
    return pm


# valid pitches in the range [low, high]
# on KEY SCALE 
def scale_pitches(low, high, root=ROOT):
    return np.array([p for p in range(low, high + 1)
                     if (p - root) % 12 in SCALE])


CHANNEL_RANGES = [(60, 84), (60, 84), (36, 59)]   # p1, p2, triangle
# TODO: add more minor and other scales
SCALE = np.array([0, 2, 4, 5, 7, 9, 11])   # major 
# roman algorithm specification i ii iii IV V vi VII
# notes                         C D   E  F  G  A  B
# in semi-tones                 0 2   4  5  7  9  11 

CHANNEL_PITCHES = [scale_pitches(lo, hi) for lo, hi in CHANNEL_RANGES]


def random_channel(rng, pitches, rest_prob=REST_PROB, max_len=MAX_NOTE_LEN, max_jump=MAX_JUMP):
    row = np.zeros(TIME, dtype=np.int16)
    t = 0
    idx = rng.integers(len(pitches))
    while t < TIME:
        length = int(rng.integers(1, max_len + 1))
        if rng.random() >= rest_prob:
            idx = np.clip(idx + rng.integers(-max_jump, max_jump + 1), 0, len(pitches) - 1)
            row[t:t + length] = pitches[idx] + 1
        t += length
    return row


def random_noise(rng, hit_prob=NOISE_HIT_PROB):
    row = rng.integers(1, NOISE_RANGE + 1, size=TIME)
    row[rng.random(TIME) >= hit_prob] = 0
    return row.astype(np.int16)


def random_genome(rng):
    rows = [random_channel(rng, p) for p in CHANNEL_PITCHES]
    return np.vstack(rows + [random_noise(rng)])


def mutate(genome, rng, p_mut=P_MUT, noise_range=NOISE_RANGE):
    """Random reset per cell. Pitched channels draw from their own in-scale range."""
    child = genome.copy()
    for ch in range(genome.shape[0]):
        mask = rng.random(genome.shape[1]) < p_mut
        if ch == NOISE:
            child[ch, mask] = rng.integers(0, noise_range + 1, size=mask.sum())
        else:
            pitches = CHANNEL_PITCHES[ch]
            vals = rng.integers(0, len(pitches) + 1, size=mask.sum())
            child[ch, mask] = np.where(vals == 0, 0, pitches[vals - 1] + 1)
    return child
