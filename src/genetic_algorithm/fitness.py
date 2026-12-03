import numpy as np
import numpy.typing as npt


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

def rythm(genome : npt.NDArray[npt.Shape["4, *"]]):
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

def to_matrix(solution):
    return np.asarray(solution, dtype=np.int16).reshape(N_CH, TIME)


def fitness(genome):
    midi = genome_to_midi(genome)
    total = (W_SMOOTH * (smothness(midi) / stability(genome))
            + W_RHYTHM * rythm(genome)
            + W_HARMONY * harmony(midi))
    return total


def fitness_func(ga_instance, solution, solution_idx):
    return fitness(to_matrix(solution))