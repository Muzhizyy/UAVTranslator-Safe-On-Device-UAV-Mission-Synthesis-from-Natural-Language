# UAV-MemTune

Standalone UAV mission generation pipeline for instruction parsing, grounding, planning, and memory reuse.

## Directory Layout

- `src/main.py`: CLI entrypoint
- `core/`: configuration, exceptions, and top-level system orchestration
- `agents/`: planner, coder, detector, rehearsal, and memory-related agents
- `grounding/`: mission IR grounding logic
- `schemas/`: schema normalization for mission IR, inventory, and plan data
- `validators/`: flight-plan validation
- `utils/`: runtime helpers plus dataset construction utilities

This cleaned repository focuses on the main UAV-MemTune pipeline. Baseline comparison code has been removed.

## Setup

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Copy `.env.example` to `.env`
3. Set `DASHSCOPE_API_KEY` in `.env`

## Run

Run commands from the `01_main_code/UAV-MemTune` directory.

- Standard mode:
  - `python src/main.py "Inspect all buildings, then inspect the largest parking lot and hover 5 seconds at each."`
- Offline rehearsal:
  - `python src/main.py dream`

## Outputs

- Flight plans: `output/missions/`
- Annotated images: `output/identified/`
- Runtime logs: `logs/`

The root `.gitignore` excludes caches, runtime outputs, experiment results, adapters, and raw data so the repository can be pushed to GitHub as source code only.
