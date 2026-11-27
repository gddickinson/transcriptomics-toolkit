# Transcriptomics Toolkit

Twenty analysis tools for bulk RNA-seq, single-cell RNA-seq and spatial transcriptomics: normalisation,
negative-binomial differential expression, gene-set enrichment, batch correction, deconvolution, cell QC and
doublets, clustering, UMAP/t-SNE, marker genes, cell-type annotation, diffusion pseudotime, pseudobulk testing,
spatially variable genes and spatial domains. Every method is implemented in plain numpy/scipy/scikit-learn, every
tool runs on synthetic count data with a known answer (negative-binomial counts with planted DE genes, cell types,
a trajectory, batch effects and a tissue layout), and every result reports how close it got to that answer. The help
on each tool is written to teach: what the method does, when to use it, how it works and where it fails.

![Home page](docs/img/home.png)

## Who it is for

- **Lab tasks:** checking an RNA-seq experiment before analysis (sample QC, PCA), finding differentially expressed
  genes and pathways, removing batch effects, estimating cell composition of bulk tissue, turning a single-cell count
  matrix into annotated cell types, ordering cells along a differentiation path, comparing conditions in multi-donor
  single-cell studies, and finding spatial patterns in Visium-style data.
- **People learning the field:** the glossary (70 terms), the interactive count-noise explorer and the "On the demo
  data" section of every tool show what each method does on data where the truth is known.
- **Job roles:** computational biologist, bioinformatics scientist (transcriptomics), single-cell data scientist,
  translational scientist.

## Tools

| id | area | level | what it does |
|---|---|---|---|
| `bulk_qc` | Bulk RNA-seq | routine | Library sizes, detected genes, sample-sample correlation; flags failed or contaminated samples |
| `bulk_norm` | Bulk RNA-seq | routine | CPM, TPM (gene lengths), median-of-ratios and upper-quartile size factors compared |
| `sample_pca` | Bulk RNA-seq | routine | PCA of log-normalised counts and a sample correlation heatmap; silhouette by condition / batch |
| `de_nb` | Bulk RNA-seq | routine | Negative-binomial GLM per gene: dispersion trend + empirical-Bayes shrinkage, Wald or LRT, BH FDR; volcano, MA, dispersion plots |
| `lfc_shrink` | Bulk RNA-seq | advanced | Adaptive shrinkage (normal-mixture prior) of log fold changes, local false sign rates |
| `ora` | Gene-set enrichment | routine | Hypergeometric over-representation of gene sets among significant genes |
| `gsea` | Gene-set enrichment | routine | Pre-ranked GSEA: running-sum ES, gene-set permutation p-values, NES, leading edge |
| `combat` | Batch effects & deconvolution | advanced | ComBat empirical-Bayes batch correction with before/after PCA and silhouettes |
| `deconv` | Batch effects & deconvolution | advanced | Cell-type proportions of bulk samples by NNLS on a single-cell signature |
| `sc_qc` | Single-cell | routine | Counts, genes and mitochondrial fraction per cell with MAD thresholds |
| `doublets` | Single-cell | advanced | Doublet scores from simulated artificial doublets (Scrublet-style kNN) |
| `hvg` | Single-cell | routine | Normalisation + log1p and highly variable genes (Seurat v3 vst or binned dispersion) |
| `cluster` | Single-cell | routine | PCA, kNN / shared-nearest-neighbour graph, Louvain communities; ARI vs truth |
| `embed` | Single-cell | routine | 2-D maps: compact UMAP re-implementation, t-SNE (scikit-learn), or PCA |
| `markers` | Single-cell | routine | One-vs-rest Wilcoxon rank-sum tests, AUC, fold change, fraction expressing |
| `annotate` | Single-cell | routine | Cell-type annotation by marker-set (module) scores per cluster or per cell |
| `pseudotime` | Trajectories & conditions | advanced | Diffusion map + diffusion pseudotime; genes changing along the trajectory |
| `pseudobulk` | Trajectories & conditions | advanced | Per cell type, sum counts per donor and test with the NB GLM; compared with cell-level tests |
| `svg_moran` | Spatial | advanced | Spatially variable genes by Moran's I with a permutation test |
| `spatial_domains` | Spatial | advanced | Tissue domains by k-means on neighbourhood-smoothed expression PCs |

12 routine and 8 advanced tools in 6 areas. The **Workflows** page chains them for six tasks (bulk DE study, batch
and composition, single-cell to annotated clusters, trajectory, pseudobulk comparison, spatial).

![A differential expression result: metrics against the planted truth and a volcano plot](docs/img/res_tool_de_nb.png)

## Quick start

```bash
git clone https://github.com/gddickinson/transcriptomics-toolkit.git
cd transcriptomics-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-web.txt
python -m txkit list                 # the tools
python -m txkit run de_nb            # run one on its synthetic demo data
```

## Run the web app

```bash
./start.sh                    # starts http://127.0.0.1:8275 in the background and opens it
./stop.sh                     # stops it
./app.sh status               # also: ./app.sh start | stop | restart  [--port N] [--open]
```

On a Mac you can also double-click **Start.command** / **Stop.command** in Finder (they run the same
commands in a Terminal window). The first start uses `$PYTHON`, `./.venv` or `python3` if it has the packages in `requirements-web.txt`;
otherwise it creates `./.venv` and installs them (about a minute). The server runs in the background (log:
`.run/web.log`); `./stop.sh` also stops one the Project Hub started from this folder. In a terminal or on Windows:
`pip install -r requirements-web.txt` then `python run_web.py` (Ctrl-C stops it).

Each tool page shows its help, a parameter form (hover the **?** for what a parameter does), the demo result, and an
upload box for your own file. The **Count noise** page is an in-browser simulator of Poisson vs negative-binomial
counts and of how replicates and dispersion set statistical power.

![Count noise explorer](docs/img/noise.png)

## Command line

```bash
python -m txkit list                                  # tools by area
python -m txkit help pseudobulk                       # help, parameters with ranges, references
python -m txkit run de_nb study.zip -p covariate=batch -p fdr=0.1 -o results/de
python -m txkit run cluster cells.csv -p resolution=0.8
```

Results go to the output folder as `result.json`, one PNG per image and one CSV per table.

## Python API

```python
from txkit import io, registry
data = io.load_path("bulk", "study.zip")            # counts + samples.csv (+ .gmt)
res = registry.get("de_nb").execute(data, {"covariate": "batch"})
res.save("results/de")

from txkit.core_nb import design_matrix, nb_de      # or call the methods directly
x, names, coef = design_matrix(data["meta"], "condition")
table = nb_de(data["counts"], x, coef)               # pandas DataFrame: log2FC, pvalue, padj, dispersions
```

## Static demo site

`python scripts/build_static.py --out site` exports every page and every tool's demo result (computed by the
Python code) as static files for GitHub Pages; the workflow in `.github/workflows/pages.yml` publishes it on push
once the repository is public. Uploading files and changing parameters need the local app.

## Input formats

| kind | file | used by |
|---|---|---|
| `bulk` | genes x samples raw counts `.csv/.tsv` (first column gene ID), or a `.zip` with `counts.csv`, optional `samples.csv` (sample, condition, batch ...), `.gmt` gene sets, `signature.csv` (deconvolution). Optional `length` column for TPM | bulk tools, `combat`, `deconv` |
| `cells` | cells x genes raw counts `.csv/.tsv` (first column cell ID; non-numeric columns, `x`, `y`, `root` and `obs_*` columns become metadata), or a `.zip` with `counts.csv`, `cells.csv` and a marker `.gmt` | single-cell, trajectory, pseudobulk and spatial tools |
| `ranked` | `.zip` with a gene table (`gene` + `stat`/`score`/`t`/`log2FC`/`logFC`, optional `padj`) and a `.gmt` | `ora`, `gsea` |

Orientation matters: bulk tables are genes in rows, single-cell tables are cells in rows. Gene-set databases (MSigDB,
GO) are not bundled; download a GMT file and upload it. Details in the [usage guide](docs/usage_guide.md).

## Validation summary

Measured by running each tool's demo with default parameters (synthetic data with known truth; numbers from the code,
see [methods](docs/methods.md)).

| tool | demo data | result |
|---|---|---|
| `bulk_norm` | 6 samples, composition effect in 3 | worst size-factor error: median-of-ratios 1.011x, library size 1.58x; TPM vs abundance Spearman 0.997 (CPM 0.829) |
| `de_nb` | 2000 genes, 4 vs 4, 10 % DE | precision 0.93, recall 0.66, observed FDR 0.071 (target 0.05); null p < 0.05 for 5.2 % of non-DE genes; without dispersion shrinkage observed FDR 0.28 |
| `lfc_shrink` | 3 vs 3 | RMSE of log2FC vs truth 1.23 -> 0.25 (low-count genes 2.38 -> 0.37) |
| `ora` / `gsea` | 30 sets, 7 planted | ORA 4/4 up sets, 0 false; GSEA 7/7 planted sets, 1 unplanted set significant |
| `combat` | 12 samples, 2 batches | silhouette by batch 0.66 -> -0.08, by condition 0.28 -> 0.74; batch shifts recovered r = 0.96 |
| `deconv` | 12 mixtures of 5 types | RMSE 0.026, r = 0.992 |
| `sc_qc` | 1200 cells, 6 % damaged | recall 1.00, precision 0.95 |
| `doublets` | 1200 cells, 6 % doublets | AUC 0.95; automatic threshold recall 0.51, precision 0.63 |
| `hvg` | 120 planted marker genes | 92 % of markers among 300 HVGs |
| `cluster` | 6 cell types | ARI 0.98 (resolution 1.5 over-clusters: 9 clusters, ARI 0.73) |
| `embed` | same | UMAP-lite kNN preservation 0.32, silhouette 0.70 in 2-D; t-SNE 0.40 / 0.62 |
| `markers` / `annotate` | same | top-10 markers 100 % planted; annotation accuracy 0.99 (cluster level), 0.97 (cell level) |
| `pseudotime` | 700 cells on a known time | Spearman 0.993; dynamic genes precision 0.84, recall 1.00 |
| `pseudobulk` | 8 donors, 3 types, 40 DE genes in monocytes | precision 0.95, recall 0.90; false positives 2 (pseudobulk) vs 214 (cell-level Wilcoxon) |
| `svg_moran` | 1024 spots, 42 SVGs | precision 0.92, recall 0.83; without normalisation precision 0.11 |
| `spatial_domains` | 4 domains | ARI 0.69 (expression only) -> 0.80 (smoothed) |

These are checks on synthetic data built to match each model's assumptions; real data are harder.

## Testing

```bash
python -m pytest -q                  # contract tests + quantitative checks against truth, about 20 s
python -m ruff check .
python scripts/screenshots.py --static "" tools noise tool/de_nb     # browser smoke test (Playwright)
```

## Project layout

```
txkit/
  core_*.py       methods (stats, norm, nb, shrink, enrich, batch, deconv, sc, doublet, embed, traj, spatial)
  synth*.py       synthetic data with ground truth (bulk, single-cell, spatial)
  io.py, io_rnaseq.py   input loaders (bulk, cells, ranked)
  tools/          one module per area; each registers its tools
  registry.py, results.py, render.py, viz.py, glossary.py, workflows.py, cli.py
  web/            FastAPI app + static front end (plain ES modules)
scripts/          build_static.py, screenshots.py
tests/            contract tests and per-area validation tests
docs/             usage_guide.md, methods.md, img/
```

See [INTERFACE.md](INTERFACE.md) for every module and function.

![Spatial domains: truth, expression-only clustering and neighbourhood-smoothed clustering](docs/img/res_tool_spatial_domains.png)

## Optional

`umap-learn` (if installed) is used when the embedding tool's method is set to `umap-learn`; nothing else needs it.

## Credits

Built by George Dickinson with Claude Code (Anthropic). Methods follow the published work cited on each tool page,
notably DESeq2 (Love, Huber & Anders 2014), edgeR (Robinson, McCarthy & Smyth 2010), ash (Stephens 2017), GSEA
(Subramanian et al. 2005), ComBat (Johnson, Li & Rabinovic 2007), Scrublet (Wolock, Lopez & Klein 2019), Seurat
(Satija et al. 2015; Stuart et al. 2019), Louvain (Blondel et al. 2008), UMAP (McInnes, Healy & Melville 2018),
t-SNE (van der Maaten & Hinton 2008), diffusion pseudotime (Haghverdi et al. 2015, 2016), pseudobulk analysis
(Squair et al. 2021; Crowell et al. 2020) and Moran's I (Moran 1950). These are independent re-implementations for
teaching and exploration; for publication-grade analyses use the reference packages.

## Licence

MIT (see LICENSE).
