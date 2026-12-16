# TrackMania RL · Initial game connection

This snapshot reconstructs the earliest available version from the source files saved in VS Code Local History on 28 November 2026. The dependency pin and these instructions were added to make the historical code easier to run.

With Python 3.12, install the client dependency using `python -m pip install -r requirements.txt`. Start TrackMania Nations Forever with TMInterface and the Python_Link plugin on port 8478. Run the scripts individually while a track is loaded.

- `python test_connection.py` checks the connection.
- `python test_telemetry.py` reads game telemetry.
- `python test_controls.py` tests driving inputs.
- `python benchmark.py` benchmarks communication with the game.
