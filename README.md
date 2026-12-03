# NES Music Generation using Genetic Algorithm

A genetic algorithm that evolves 10-second NES chiptune samples. Each genome is a 4-channel matrix (pulse 1, pulse 2, triangle, noise) of 80 sixteenth-note steps at 120 BPM. The best genome is exported as MIDI and synthesized to WAV with the `nesmdb_api` Docker service.

## Running the genetic algorithm

```bash
# 1. Start the synthesis API (port 5555); MIDI/WAV files live under DATA_MOUNT_POINT
cd nesmdb_api
DATA_MOUNT_POINT=/abs/path/to/data docker compose up --build -d
cd ..

# 2. Install dependencies and run the GA
uv sync
uv run python main.py
```

Output: `best.mid` in `$DATA_MOUNT_POINT` and the synthesized WAV in `$DATA_MOUNT_POINT/test/`. If the API is offline, synthesis is skipped.

## Configuration

- Hyperparameters (population, generations, mutation/crossover rates, BPM, duration, root note, fitness weights `W_*`) are constants at the top of `main.py`.
- Genome encoding: `src/genetic_algorithm/genome.py`; fitness: `src/genetic_algorithm/fitness.py`.
- API URL (`http://localhost:5555`): `src/nesmdb/MIDI.py`.
