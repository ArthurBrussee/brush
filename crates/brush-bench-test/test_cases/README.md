Python project to generate reference gradients with gSplat.


To use this, please install `uv`. Then:
- To generate new samples, use `uv run generate_reference.py`.
- To run the benchmarks, use `uv run bench.py`.

The py files can also be used like a notebook in VS Code's interactive window. Just run
the file with uv beforehand so the environment is set up.

`camera_reference.json` holds COLMAP's own projections for every camera model
Brush loads, checked by `tests/camera_reference.rs`. Regenerate it with
`uv run generate_camera_reference.py`.
