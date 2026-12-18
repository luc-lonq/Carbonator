# aim-mapper

Generate osu!standard **aim maps** (big jumps, cross screen) from a song and nothing else.

```bash
python -m aim_mapper.generate song.mp3
```

The map goes to `generated/` as an `.osz`.

## Install

Requires Python 3.10+ and [ffmpeg](https://ffmpeg.org)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

The trained models are in `models/` (20 MB): nothing to download or train, and no graphics card needed. A map takes a few seconds on the CPU.

## Options

By default, every setting follows the maps of the dataset at a similar BPM (± 20).

| Option | Effect |
|---|---|
| `--sliders 0.3` | slider share |
| `--density 0.45` | notes per grid step |
| `--bursts 0.1` | burst share |
| `--combos 0.35` | share of notes opening a new combo |
| `--jumps 330`, `--contrast 80` | average jump size, and difference between calm and intense passages, in px |
| `--cross-screen`, `--no-cross-screen` | by default, cross-screen on when the song is slow (230 BPM or less in the grid) |
| `--bpm 182 --offset 430` | when the detected BPM is wrong |
| `--triplets`, `--no-triplets` | when 1/3 rhythms are not detected properly |
| `--seed 1` | change the seed to get another version of the map |

## Web app

A FastAPI backend (`aim_mapper/api/`: one module per part of the API) and a React + daisyUI front (`web/`): log in with osu!, upload an mp3 or ogg, give a title and an artist, optionally the same settings as the CLI, then download the `.osz`. Every map is kept with the player who made it: the `.osz` files and a SQLite base (`maps.db`) go to `storage/`.

### Development

The login needs an osu! OAuth application (<https://osu.ppy.sh/home/account/edit#oauth>) with the callback `http://localhost:5173/api/auth/callback`. Put its id and secret in a `.env` at the root (ignored by Git):

```bash
OSU_CLIENT_ID=
OSU_CLIENT_SECRET=
OSU_REDIRECT_URI=
```

In containers, with hot reload of `aim_mapper/` and `web/src/`:

```bash
docker compose up --build
```

The front is on http://localhost:5173, the API on http://localhost:8000 (docs at `/docs`).

### Production

```bash
docker compose -f docker-compose.prod.yml up -d --build
```

The app is on http://localhost:8080. nginx serves the front and passes `/api` to the API container. The API image uses the CPU build of PyTorch.

Dev and prod share the `storage` Docker volume, so maps survive restarts and rebuilds (`down -v` deletes them). They also share the same containers: starting one stops the other.

Without Docker (needs ffmpeg and Node), in two terminals:

```bash
pip install -e ".[api,dev]"
uvicorn aim_mapper.api:app --reload
```

```bash
cd web && npm install && npm run dev
```

Here maps go to `storage/` in the project (or `$AIM_MAPPER_STORAGE`).

## How it works

```
            ┌─► rhythm model ────► notes, sliders, bursts, new combos ─┐
song ─► grid┤                                                          ├─► placement model ─► .osu
            └─► intensity model ─► wanted jump size, kiai sections ────┘
```

1. **Grid** (`audio.py`): the tempo is tracked over the whole song, including BPM changes and passages in 1/3. The song is cut into steps of 50 to 100 ms: two steps make a jump.
2. **Rhythm** (`rhythm.py`): an encoder listens to the song, a GRU writes one label per step.
3. **Intensity** (`intensity.py`): guesses when the jumps should be big, and where the kiai is.
4. **Placement** (`placement.py`): a small transformer (3 M parameters) places each object among 768 cells, then chooses the shape and direction of sliders and bursts.
5. **Rules** that are imposed rather than learned: readable overlaps, nothing outside the playfield, the same few slider shapes and angles over the whole map.

`generate.py` puts everything together. `make_map(song_bytes, ...)` returns the text of the `.osu` file, and `compose(...)` runs the three models on a grid.

## Results (v0.10)

`python -m aim_mapper.evaluate` maps 49 songs the models never heard, and compares them with the maps of real mappers.

| | Mappers | Generated |
|---|---|---|
| Notes per second | 5.3 | 5.8 |
| Average jump | 338 px | 350 px |
| Slider share | 21 % | 20 % |
| New combos on the same notes as the mapper (F1) | 0.75 between two mappers | 0.64 (metronome: 0.52) |
| Jumps grow at the same moments as the mapper's (correlation) | 0.68 between two mappers | 0.59 |
| Classifier telling generated maps from real ones (AUC, 0.5 = cannot tell) | 0.51 between mappers | 0.80 |

Known weaknesses: too few sliders on slow songs, jumps too regular, calm parts too busy, maps that look alike from one song to the next.

## Train

The maps come from [CARBONE'S AIM COLLECTION](https://osucollector.com/collections/21770/CARBONE'S-AIM-COLLECTION), which Carbone extended and adjusted for this project:.

The dataset itself is not in this repository: maps and songs belong to their authors. It is a zip of the collection with a `manifest.csv` listing the maps (`osu_path`, `audio_path`, `mode`, `title`, `artist`, `diff`, `creator`, `beatmap_id`). Put the zip in `data/` and set its name in `aim_mapper/dataset.py`.

```bash
pip install -e ".[train,dev]"
```

| Notebook | Role | Output |
|---|---|---|
| `01_sequences` | sorts the collection, keeps aim maps | `data/sequences.npz` |
| `02_objects` | sliders and bursts as objects | `data/objects.npz` |
| `03_rhythm_data` | beat grid, audio and labels per step, habits per BPM | `data/rhythm.npz`, `models/bpm_profiles.npz` |
| `04_placement` | trains the placement model | `models/placement.pt` |
| `05_rhythm` | trains the rhythm model | `models/rhythm.pt` |
| `06_intensity` | trains the intensity model, checks the whole chain | `models/intensity.pt` |

A notebook loads its model if the file is already there: delete the file to train again.
To train on another computer than the one holding the project, run `scripts/train_on_gpu.sh` there.

## Tests

```bash
python -m pytest
```

## Credits

- [osuT5](https://github.com/gyataro/osuT5), for the starting idea of the rhythm model.

