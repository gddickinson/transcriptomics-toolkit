# INTERFACE: navigation map

## Top level
| Path | Purpose |
|---|---|
| `README.md` | Overview, tool table, quick start, "Run the web app", CLI, Python API, inputs, validation summary |
| `CLAUDE.md` | Instructions for Claude (conventions, commands) |
| `ROADMAP.md` / `SESSION_LOG.md` | Done / next / ideas; dated session entries |
| `docs/usage_guide.md` | Input formats, parameters that matter, worked CLI and Python examples |
| `docs/methods.md` | Per tool: algorithm, assumptions, validation as measured, references; synthetic data description |
| `docs/img/` | Screenshots used by the README (`scripts/screenshots.py --shots`) |
| `run_web.py` | Start the web app on http://127.0.0.1:8275 |
| `app.sh`, `start.sh`, `stop.sh`, `Start.command`, `Stop.command` | Start/stop the web app in the background (`./app.sh start\|stop\|status\|restart [--port N] [--open]`; pid, port and log in `.run/`, git-ignored); first start creates `.venv` if needed; the `.command` files are the macOS double-click versions |
| `requirements-web.txt` | Pinned runtime + test dependencies (numpy, scipy, scikit-image, scikit-learn, pandas, networkx, fastapi ...) |
| `.github/workflows/pages.yml` | Tests + static site to GitHub Pages (only when the repo is public) |

## Package `txkit/`
| Module | Contents |
|---|---|
| `registry.py` | `Param`, `Tool` (`resolve`, `execute`, `describe`), `register`, `get`, `all_tools`, `areas`, `LEVELS` |
| `results.py` | `Result`: `metric`, `image`, `table`, `plot` (bar charts padded so edge bars stay inside the axes), `note`, `to_dict`, `save` |
| `render.py` | Colour maps, `to_rgb`, `composite`, `to_png_data_url`, `slug` |
| `viz.py` | Result helpers: `PALETTE`, `COLOUR_NAMES`, `sub` (subsample), `groups` (scatter per label), `heat` (crisp upscaled matrix), `volcano`, `spot_map`, `label_codes`, `categorical_rgb`, `legend_note` |
| `io.py` | `load(kind, bytes, name)`, `load_path`, `KINDS` (image, stack, volume, table, text + RNA-seq kinds), `MAX_UPLOAD` |
| `io_rnaseq.py` | `load_bulk` (genes x samples + samples.csv / .gmt / signature.csv / length), `load_cells` (cells x genes + cells.csv / .gmt; x, y, root, obs_* metadata), `load_ranked` (gene table + .gmt), `guess_condition`, `KINDS_RNASEQ` |
| `core_stats.py` | `bh`, `precision_recall`, `auc`, `ari`, `silhouette`, `pca`, `spearman`, `corr_matrix`, `confusion` |
| `core_norm.py` | `library_sizes`, `cpm`, `tpm`, `size_factors_mor`, `size_factors_uq`, `size_factors`, `log_norm`, `top_variable`, `sc_lognorm` |
| `core_nb.py` | NB GLM DE: `design_matrix`, `nb_loglik`, `fit_glm` (IRLS), `dispersion_moments`, `dispersion_gw` (Cox-Reid grid), `dispersion_trend` (gamma GLM), `prior_variance`, `dispersion_map`, `nb_de` (full pipeline, Wald / LRT, BH) |
| `core_shrink.py` | `ash` (normal-mixture adaptive shrinkage, lfsr), `normal_prior` |
| `core_enrich.py` | `ora` (hypergeometric), `gsea` (running sum, gene-set permutations, NES, leading edge), `parse_gmt` |
| `core_batch.py` | `combat` (parametric EB, mean-only option) |
| `core_deconv.py` | `marker_genes`, `deconvolve` (NNLS) |
| `core_sc.py` | `qc_metrics`, `mad_outlier`, `hvg` (vst / dispersion), `scale`, `preprocess`, `knn`, `knn_graph` (SNN), `cluster_graph` (Louvain), `rank_genes` (Wilcoxon + AUC), `module_score` |
| `core_doublet.py` | `doublet_scores` (simulated doublets, kNN), `auto_threshold` (Otsu) |
| `core_embed.py` | `tsne`, `fuzzy_graph`, `umap_lite`, `umap_learn` (optional package), `knn_preservation` |
| `core_traj.py` | `diffusion_map`, `dpt`, `pick_root`, `dynamic_genes` (binned ANOVA) |
| `core_spatial.py` | `spatial_weights`, `morans_i` (permutation + normal approx.), `smooth_features`, `spatial_domains`, `raster`, `upscale` |
| `synth.py` | `nb` (gamma-Poisson sampler), `gene_names`, `make_bulk` (DE, dispersions, batches, gene sets), `make_tpm_demo` (lengths, composition), `make_mixtures` (deconvolution) |
| `synth_sc.py` | `make_cells` (types, markers, damaged cells, doublets; cached), `clean_cells`, `make_conditions` (donors x conditions), `make_trajectory` |
| `synth_spatial.py` | `DOMAINS`, `domain_map`, `make_spatial` (grid, domains, marker + gradient SVGs, depth gradient) |
| `glossary.py` | `GLOSSARY` (70 terms) |
| `workflows.py` | `WORKFLOWS` (6 workflows with roles) |
| `cli.py` / `__main__.py` | `python -m txkit list / help TOOL / run TOOL [FILE] -p k=v -o DIR` |

## Tools `txkit/tools/` (import order = display order)
| Module | Tools | Area |
|---|---|---|
| `bulk.py` | `bulk_qc` (`sample_qc`), `bulk_norm`, `sample_pca` | Bulk RNA-seq |
| `bulk_de.py` | `de_nb` (`run_de` helper), `lfc_shrink` | Bulk RNA-seq |
| `enrich.py` | `ora`, `gsea` | Gene-set enrichment |
| `bulk_adv.py` | `combat`, `deconv` | Batch effects & deconvolution |
| `sc_prep.py` | `sc_qc`, `doublets`, `hvg` | Single-cell |
| `sc_cluster.py` | `cluster`, `embed`, `markers`, `annotate`; `pipeline` (cached normalise/HVG/PCA/graph/Louvain shared by these) | Single-cell |
| `sc_adv.py` | `pseudotime`, `pseudobulk` (`aggregate`) | Trajectories & conditions |
| `spatial.py` | `svg_moran`, `spatial_domains` | Spatial |
| `_common.py` | input checks: `bulk`, `cells`, `integer_counts`, `meta_col`, `truth`, `top_table` | (not a tool) |

## Web `txkit/web/`
| File | Contents |
|---|---|
| `app.py` | FastAPI: `/api/info`, `/api/tools`, `/api/demo/{id}` (cached), `POST /api/run/{id}`, `/api/glossary`, `/api/workflows`, `/api/docs/{name}`; `STATIC_ENDPOINTS` |
| `static/index.html`, `main.js` | Shell and lazy router (`noise` page registered here) |
| `static/core.js`, `style.css` | Shared kit (do not edit) |
| `static/style_app.css` | Accent palette and page styles |
| `static/home.js`, `tools.js`, `result.js`, `plot.js`, `md.js`, `docs.js`, `workflows.js`, `static_api.js` | Template pages: home, tool catalogue and pages, result rendering, SVG plots, markdown, docs, workflows, static-site API |
| `static/noise.js` | Count noise explorer: Poisson vs NB histograms, mean-variance curve, power vs replicates |
| `static/nbsim.js` (+ `nbsim.test.mjs`) | Pure samplers (normal, gamma, Poisson, NB) and the power simulation |
| `static/background.js` | Faint animated spot grid with drifting expression domains (off under reduced motion) |
| `static/icon.svg` | Icon: two strands with spots |

## Scripts and tests
| Path | Purpose |
|---|---|
| `scripts/build_static.py` | Export the static demo site (real API responses as JSON) |
| `scripts/screenshots.py` | Playwright smoke test of routes (`--static`), README screenshots (`--shots`) |
| `tests/test_registry.py`, `tests/test_web.py` | Contract tests: documentation, demos, CLI, API, static build, JS tests |
| `tests/test_bulk.py` | BH, size factors, TPM, NB DE accuracy and calibration, dispersion shrinkage, LRT, shrinkage, ComBat, deconvolution, bulk QC |
| `tests/test_enrich.py` | ORA vs Fisher, planted sets, GSEA null and running sum, GMT parsing |
| `tests/test_singlecell.py` | QC, doublets, HVGs, clustering ARI, UMAP-lite, Wilcoxon AUC vs sklearn, markers, annotation, pseudotime, pseudobulk |
| `tests/test_spatial.py` | Weights, Moran's I on gradient/noise, SVG accuracy, normalisation effect, domains, raster |
| `tests/test_io.py` | Loaders for bulk / cells / ranked files (CSV and ZIP), errors, CLI on a file |

## Data flow
Upload or file -> `io.load(kind)` (`io_rnaseq`) -> dict (`counts`/`X`, `genes`, `meta`/`obs`, `gene_sets`, ...)
-> `Tool.execute` -> tool `_run` calls `core_*` functions -> `Result` (metrics, plots, images, tables, notes)
-> CLI folder / JSON for the web app / static site. Demos: `synth*.py` -> same dict plus `truth` -> metrics against
the truth. Single-cell tools share `sc_cluster.pipeline` (cached by data hash and parameters).
