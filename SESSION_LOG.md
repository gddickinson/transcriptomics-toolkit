# Session log

## 2026-11-27: start/stop scripts
- `Start.command` / `Stop.command`: double-click in Finder (macOS); tested through `open` (Terminal), first run built `.venv`.
- `./start.sh`, `./stop.sh` and `./app.sh start|stop|status|restart` (background server, `.run/` pid/port/log,
  first start creates `.venv` if no Python has the requirements). Checked: start, already-running, custom port,
  port held by another program (refuses, never stops it), stopping a server started outside the script, fresh `.venv`.

## 2026-11-27: project created and first full build
- Scaffolded from the shared analysis-toolkit template (registry -> CLI / web / static demo / tests).
- Built 20 tools in 6 areas (12 routine, 8 advanced): bulk QC, normalisation, sample PCA, NB GLM differential
  expression, LFC shrinkage, ORA, GSEA, ComBat, NNLS deconvolution, cell QC, doublets, HVGs, Louvain clustering,
  UMAP-lite / t-SNE, Wilcoxon markers, marker-set annotation, diffusion pseudotime, pseudobulk DE, Moran's I SVGs,
  spatial domains. Removed the template `spots` example.
- Input kinds `bulk`, `cells`, `ranked` in `io_rnaseq.py` (CSV or ZIP with samples.csv / cells.csv / .gmt /
  signature.csv). Orientation documented: bulk = genes in rows, single-cell = cells in rows.
- Decisions:
  - NB GLM vectorised over genes (IRLS with einsum); dispersions by grid search on the Cox-Reid profile likelihood,
    gamma-GLM trend, log-normal prior (DESeq2 recipe). No Cook's outliers or independent filtering (documented).
  - LFC shrinkage via ash-style normal mixture (not apeglm's Cauchy prior); the DESeq2 2014 normal prior as option.
  - Louvain from networkx; Leiden left out (networkx 3.7's `leiden_communities` returned mostly singleton
    communities on a test graph, so it was not used). UMAP implemented as a compact "UMAP-lite" for teaching;
    `umap-learn` optional.
  - Pseudobulk demo donor effects apply to 30 % of genes: with effects on every gene, cells clustered by donor
    instead of cell type (unrealistic).
  - Bar charts get invisible padding in `Result.plot` so edge bars are not clipped (plot.js is shared).
- Measured validation (demo data, default parameters): DE precision 0.93 / recall 0.66 / observed FDR 0.071 (0.28
  without dispersion shrinkage); null p calibrated (5.2 % < 0.05); shrinkage RMSE 1.23 -> 0.25; GSEA 7/7 planted sets
  (+1 random set); ComBat batch silhouette 0.66 -> -0.08; deconvolution RMSE 0.026; damaged-cell recall 1.00;
  doublet AUC 0.95 (recall 0.51 at the automatic threshold); clustering ARI 0.98; annotation 0.99; pseudotime
  Spearman 0.993; pseudobulk precision 0.95 / recall 0.90 with 2 false positives vs 214 for cell-level tests; Moran's
  I precision 0.92 / recall 0.83; spatial domain ARI 0.69 -> 0.80 with smoothing.
- Front end: count-noise explorer page (`noise.js` + tested `nbsim.js`), spot-grid background, new icon.
- Checks: pytest, ruff, static smoke test of every route, screenshots in `docs/img/`.
- Next: sparse matrices and real-data readers, DESeq2 outlier handling, differential abundance (see ROADMAP).
