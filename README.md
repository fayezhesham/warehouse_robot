# Warehouse Bot

Warehouse Bot is a two-part project for warehouse navigation simulation:

- A Streamlit app (`app.py`) that converts a warehouse blueprint image into a logical occupancy grid (for the Digital Signal Processing course project).
- A Pygame simulator (`pygame_app.py`) that runs robot pathfinding and NPC movement on either built-in maps or the generated grid (for Artificial Intelligence 1 course project).

## Project Files

- `app.py`: Blueprint-to-grid converter UI (Streamlit + image processing pipeline).
- `pygame_app.py`: Interactive robot simulation using A* pathfinding.
- `temp_grid.json`: Temporary grid file used when launching Pygame from Streamlit.

## Features

- Automatic blueprint thresholding (supports light/dark style plans).
- Morphological cleanup and connected-component shelf detection.
- Grid export with semantic cell values:
  - `0` = Navigable aisle/free space
  - `1` = Shelf/rack obstacle
  - `2` = Gate/boundary gap
- Direct launch of the Pygame simulator from the Streamlit app.
- Multi-agent environment with moving NPCs and dynamic replanning.

## Requirements

Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

## How To Run

### 1. Run the Streamlit app

```bash
streamlit run app.py
```

In the web app:

1. Upload a warehouse blueprint image.
2. Tune processing controls in the sidebar if needed.
3. Generate the grid.
4. Optionally click **Run Pygame Simulation** to open the simulator with the generated grid.

### 2. Run the Pygame simulator directly

Built-in demo maps:

```bash
python pygame_app.py
```

Use a generated/custom grid JSON file:

```bash
python pygame_app.py temp_grid.json
```

## Typical Workflow

1. Start Streamlit.
2. Upload blueprint and generate a grid.
3. Launch Pygame from Streamlit or run `pygame_app.py` manually with the JSON grid.
4. In Pygame, select gate/shelf/robot start and observe A* navigation with NPC traffic.

## Notes

- `temp_grid.json` is overwritten when you launch a new simulation from Streamlit.
- Keep `app.py` and `pygame_app.py` in the same folder for the Streamlit launch button to find the simulator script.
