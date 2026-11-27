"""Transcriptomics Toolkit: bulk, single-cell and spatial RNA-seq analysis with synthetic ground truth.

Subpackages and modules:
- registry.py  Param, Tool, register(), get(), all_tools(): the tool registry everything else reads
- results.py   Result (metrics, images, tables, plots, notes; save to a folder)
- render.py    arrays -> PNG data URLs (colour maps, label colours, composites)
- io.py        input loaders by kind (image, stack, volume, table, text + bulk, cells, ranked from io_rnaseq.py)
- synth*.py    synthetic data with ground truth for demos and tests (bulk, single-cell, spatial)
- core_*.py    the methods (pure functions); viz.py result-plot helpers
- tools/       one module per group of tools; importing it registers them
- cli.py       `python -m txkit list | help TOOL | run TOOL [FILE]`
- web/         FastAPI app + static front end (`python run_web.py`)
"""
__version__ = "0.1.0"
