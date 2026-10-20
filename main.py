"""NES music generation with a genetic algorithm (PyGAD).

Genome: (N_CH, TIME) integer matrix, flattened to 1D for PyGAD.
  - Channels 0-2 (pulse 1, pulse 2, triangle): 0 = rest, 1..128 = MIDI pitch + 1
  - Channel 3 (noise): 0 = rest, 1..16 = noise period
"""
from itertools import groupby

from nesmdb.MIDI import MIDIHandler

import numpy as np
import pretty_midi
import pygad
import os

# ============================================================
# Hyperparameters
# ============================================================
RNG_SEED = 42

# GA
POP_SIZE = 50
NUM_GENERATIONS = 1000 
NUM_PARENTS_MATING = 20
PARENT_SELECTION = "tournament"
KEEP_ELITISM = 2
P_MUT = 0.005
P_CROSS = 0.9
P_CHANNEL_CROSS = 0.3          # share of crossovers that swap whole channels

# Song
N_CH = 4
DURATION = 10.0                # seconds
BPM = 120
STEP = 60 / BPM / 4            # 16th note = 0.125 s
TIME = int(DURATION / STEP)    # 80
BEAT = 4                       # steps per beat
VELOCITY = 15
ROOT = 9                       # 0 = C
SCALE = np.array([0, 2, 4, 5, 7, 9, 11])   # major
CHANNEL_RANGES = [(60, 84), (60, 84), (36, 59)]   # p1, p2, triangle
NOISE_RANGE = 16
PITCHED = [0, 1, 2]
NOISE = 3

# Initialization
REST_PROB = 0.25
MAX_NOTE_LEN = 8
MAX_JUMP = 2
NOISE_HIT_PROB = 0.3

# Fitness
W_SMOOTH = 15
W_RHYTHM = 20
W_HARMONY = 5
W_NOISE_RHYTHM = 5
TARGET_REST = 0.25
MAX_REST_RUN = 8
TARGET_NOISE_HIT = 0.3

OUTPUT_MIDI = "best.mid"

rng = np.random.default_rng(RNG_SEED)


# ============================================================
# Genome generation
# ============================================================
def scale_pitches(low, high, root=ROOT):
    return np.array([p for p in range(low, high + 1)
                     if (p - root) % 12 in SCALE])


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


# ============================================================
# MIDI export
# ============================================================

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


# ============================================================
# Fitness
# ============================================================
# weights based on https://github.com/taimurshaikh/MusicGeneticAlgorithm/blob/d00ba0cf4c32173b935a4bd9a300ac428c01fa6d/genetic.py#L101
HARMONY_TABLE = {0: -20, 1: 5, 2: 5, 3: 50, 4: 50, 5: 30,
                 6: -10, 7: 50, 8: 10, 9: 40, 10: -2, 11: -2}

def stability(genome):
    upper_bound = genome.shape[-1]
    result = [len(list(groupby(ch))) for ch in genome]
    return np.mean(result)

def smothness(genoma_midi):
    score = 0
    for inst in genoma_midi.instruments:
        if inst.name != "no":
            # get transitions
            for start, end in zip(inst.notes, inst.notes[1:]):
                diff = abs(end.pitch - start.pitch)
                if diff < 2: score += 0.1
                elif diff < 11: score += 1  # strenght same octave
                else: score += 1 / diff
    return score

def rythm(genome):
    score = 0
    for channel in genome:
        score += (channel == 0).sum() / channel.size
    return score

def harmony(genoma_midi):
    scores = [HARMONY_TABLE[abs(end.pitch - start.pitch) % 12] / 50
              for inst in genoma_midi.instruments for start, end in zip(inst.notes, inst.notes[1:]) if inst.name != "no"]
    return np.mean(scores) if scores else 0.0


def channel_rhythm(row, notes, target_rest=TARGET_REST, max_rest_run=MAX_REST_RUN, beat=BEAT):
    density = max(0.0, 1 - abs(np.mean(row == 0) - target_rest) / target_rest)
    longest = max((len(list(r)) for v, r in groupby(row) if v == 0), default=0)
    rest_pen = 1.0 if longest <= max_rest_run else max_rest_run / longest
    on_beat = np.mean([s % beat == 0 for _, s, _ in notes]) if notes else 0.0
    return (density + rest_pen + on_beat) / 3


def fitness(genome):
    midi = genome_to_midi(genome)
    total = (W_SMOOTH * (smothness(midi) / stability(genome))
            + W_RHYTHM * rythm(genome)
            + W_HARMONY * harmony(midi))
    return total

# ============================================================
# Crossover
# ============================================================
def channel_crossover(a, b, rng):
    mask = rng.random(a.shape[0]) < 0.5
    return np.where(mask[:, None], a, b)


def two_point_crossover(a, b, rng, beat=BEAT):
    child = a.copy()
    n = a.shape[1] // beat
    for ch in range(a.shape[0]):
        i, j = sorted(rng.choice(np.arange(1, n), size=2, replace=False))
        child[ch, i * beat:j * beat] = b[ch, i * beat:j * beat]
    return child


def crossover(a, b, rng, p_cross=P_CROSS, p_channel=P_CHANNEL_CROSS):
    if rng.random() > p_cross:
        return a.copy()
    if rng.random() < p_channel:
        return channel_crossover(a, b, rng)
    return two_point_crossover(a, b, rng)


# ============================================================
# Mutation
# ============================================================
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


# ============================================================
# PyGAD adapters (flat 1D <-> (N_CH, TIME))
# ============================================================
def to_matrix(solution):
    return np.asarray(solution, dtype=np.int16).reshape(N_CH, TIME)


def fitness_func(ga_instance, solution, solution_idx):
    return fitness(to_matrix(solution))


def crossover_func(parents, offspring_size, ga_instance):
    """PyGAD signature: (parents, offspring_size, ga_instance) -> offspring array."""
    offspring = np.empty(offspring_size, dtype=parents.dtype)
    n_parents = parents.shape[0]
    for k in range(offspring_size[0]):
        i, j = rng.choice(n_parents, size=2, replace=False)
        child = crossover(to_matrix(parents[i]), to_matrix(parents[j]), rng,
                          p_cross=P_CROSS, p_channel=P_CHANNEL_CROSS)
        offspring[k] = child.ravel()
    return offspring


def mutation_func(offspring, ga_instance):
    """PyGAD signature: (offspring, ga_instance) -> mutated offspring array."""
    for k in range(offspring.shape[0]):
        offspring[k] = mutate(to_matrix(offspring[k]), rng, p_mut=P_MUT).ravel()
    return offspring


def on_generation(ga_instance):
    _, best_fit, _ = ga_instance.best_solution(pop_fitness=ga_instance.last_generation_fitness)
    print(f"Generation {ga_instance.generations_completed:4d} | best fitness = {best_fit:.3f}")


def initial_population():
    return np.vstack([random_genome(rng).ravel() for _ in range(POP_SIZE)])


# ============================================================
# Main
# ============================================================
def main():
    midi_handler = MIDIHandler()

    ga = pygad.GA(
        num_generations=NUM_GENERATIONS,
        num_parents_mating=NUM_PARENTS_MATING,
        fitness_func=fitness_func,
        initial_population=initial_population(),
        gene_type=int,
        parent_selection_type=PARENT_SELECTION,
        keep_elitism=KEEP_ELITISM,
        crossover_type=crossover_func,
        mutation_type=mutation_func,
        on_generation=on_generation,
        random_seed=RNG_SEED,
        suppress_warnings=True,
    )
    ga.run()


    solution, best_fit, _ = ga.best_solution(pop_fitness=ga.last_generation_fitness)
    best_per_gen = np.array(ga.best_solutions_fitness)
    np.save("test1.npy", best_per_gen)

    best = to_matrix(solution)
    print(f"\nBest fitness: {best_fit:.3f}")

    output_midi = os.path.join(
        midi_handler.data_mount_point, "best.mid"
    )
    genome_to_midi(best).write(output_midi)
    print(f"Saved best song to {output_midi}")

    synth_info = midi_handler.synthesize(output_midi, output_dir=os.path.join(
        midi_handler.data_mount_point, "test"
    ))
    print(synth_info)

    return best


if __name__ == "__main__":
    main()
