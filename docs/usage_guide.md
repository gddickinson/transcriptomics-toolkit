# Usage guide

## Three ways to run a tool

1. **Web app**: `python run_web.py`, open http://127.0.0.1:8275, pick a tool, read its help, hover the **?** next to
   any parameter, upload a file (or keep the demo data) and press **Run**. Tables download as CSV.
2. **Command line**: `python -m txkit list`, `python -m txkit help TOOL`,
   `python -m txkit run TOOL my_file.zip -p name=value -o results/`.
3. **Python**:
   ```python
   from txkit import registry, io
   data = io.load_path("bulk", "my_study.zip")
   res = registry.get("de_nb").execute(data, {"fdr": 0.05})
   res.save("results/")      # result.json + PNGs + CSVs
   ```

Without a file, every tool runs on its synthetic demo data and also reports accuracy against the known truth.

## Input files

### `bulk`: genes x samples counts

A CSV/TSV with genes in rows and samples in columns; the first column holds gene IDs:

```
gene,ctrl_1,ctrl_2,ctrl_3,trt_1,trt_2,trt_3,length
ACTB,10234,9876,11021,10456,9988,10102,1852
MYC,312,298,350,890,912,845,2365
```

- Values must be **raw integer counts** (featureCounts, HTSeq, Salmon/tximport `countsFromAbundance`). TPM or CPM
  tables are rejected by the DE tools.
- An optional `length` (or `gene_length`) column in bp enables TPM in `bulk_norm`.
- For metadata, gene sets or a deconvolution signature, upload a `.zip` holding:
  - `counts.csv` (the table above; the file name must contain "count"),
  - `samples.csv`: first column = sample name matching the count columns, then e.g. `condition`, `batch`, `donor`,
  - any `.gmt` gene-set file,
  - `signature.csv` (for `deconv`): first column gene ID, one column per cell type with mean normalised expression.
- Without `samples.csv`, the `condition` column is guessed from sample names by removing a trailing number
  (`ctrl_1`, `ctrl_2` -> `ctrl`).

### `cells`: cells x genes counts (single-cell and spatial)

Cells (or spots) in rows, genes in columns, first column the cell ID. Non-numeric columns, columns named `x`, `y` or
`root`, and columns starting with `obs_` are treated as metadata. Or a `.zip` with `counts.csv`, `cells.csv` (first
column = cell ID; e.g. `sample`, `condition`, `cell_type`, `x`, `y`, `root`) and a marker `.gmt`.

If your matrix is genes x cells (as in 10x `.mtx` or many published tables), transpose it first, e.g.
`pd.read_csv("m.csv", index_col=0).T.to_csv("cells.csv")`. Mitochondrial genes are found by name prefix (`MT-` human,
`mt-` mouse; set `mito_prefix`). Very large matrices (more than ~50 000 cells) are slow in this toolkit: it holds
dense arrays; use scanpy for atlas-scale data.

### `ranked`: a gene table plus gene sets (enrichment)

A `.zip` containing a gene table (`gene` column, a score column `stat`, `score`, `t`, `log2FC` or `logFC`, optional
`padj`) and a `.gmt` file. The DE tool's "Top genes" CSV plus a GMT from MSigDB works.

### GMT format

One gene set per line, tab separated: name, description (may be empty), then genes.

```
HALLMARK_EXAMPLE	description	GENE1	GENE2	GENE3
```

## Parameters that matter most

| tool | parameter | advice |
|---|---|---|
| `de_nb` | `covariate` | Add known nuisance factors (`batch`, `donor` for paired designs). Do not correct counts with ComBat first. |
| `de_nb` | `shrink_disp` | Keep on. Off is for teaching: with few replicates the FDR is no longer controlled (demo: 0.28 observed). |
| `gsea` | `n_perm` | The smallest p-value is 1/(n_perm + 1); with hundreds of sets use 10 000. |
| `ora` | `direction` | Test up and down genes separately; the universe is the tested genes, not the genome. |
| `sc_qc` | `nmads`, `max_mito` | Thresholds are data-driven; inspect the scatter plots before removing cells. |
| `hvg` | `n_top` | 1000-3000 for a whole transcriptome. |
| `cluster` | `resolution`, `k` | Compare a few resolutions and keep the one whose clusters have distinct markers. |
| `embed` | `min_dist`, `perplexity` | Change the look, not the biology: never call clusters from the 2-D map. |
| `pseudotime` | `root` | Choose the start with biology (stem-cell markers, earliest time point); mark it with a `root` column. |
| `pseudobulk` | `sample_col` | Must be the biological replicate (donor, animal), not a technical lane. |
| `svg_moran` | `normalise`, `n_perm` | Always normalise; enough permutations for FDR across many genes. |
| `spatial_domains` | `alpha`, `n_iter` | More smoothing = smoother domains but thin layers disappear. |

## Worked example: command line, bulk DE study

```bash
# 1. pack the count table and metadata
zip study.zip counts.csv samples.csv hallmark.gmt
# 2. check samples, then test, then pathways
python -m txkit run bulk_qc study.zip -o out/qc
python -m txkit run sample_pca study.zip -p color_by=batch -o out/pca
python -m txkit run de_nb study.zip -p covariate=batch -o out/de
# 3. GSEA on the DE statistics: take the table from out/de and zip it with the GMT
cp out/de/*top_genes.csv de.csv
zip ranked.zip de.csv hallmark.gmt
python -m txkit run gsea ranked.zip -p n_perm=5000 -o out/gsea
```

Note that the DE tool's "Top genes" table lists at most 200 genes. For GSEA over every gene, write the full table from
Python (next example).

## Worked example: Python, single-cell to pseudobulk

```python
import numpy as np
import pandas as pd
from txkit import io, registry
from txkit.core_enrich import gsea, parse_gmt
from txkit.core_nb import design_matrix, nb_de
from txkit.tools.sc_adv import aggregate
from txkit.tools.sc_cluster import pipeline

cells = io.load_path("cells", "two_conditions.zip")         # counts.csv + cells.csv (sample, condition)
registry.get("sc_qc").execute(cells).save("out/qc")
registry.get("cluster").execute(cells).save("out/cluster")

# use the clusters (or annotated types) as the cell-type labels for pseudobulk
cells["obs"]["cluster"] = pipeline(cells)["clusters"].astype(str)   # same cached result as the cluster tool
registry.get("pseudobulk").execute(cells, {"celltype_col": "cluster"}).save("out/pseudobulk")

# the full DE table for one cluster, then GSEA with your own GMT
obs = cells["obs"]
counts, samples, _ = aggregate(cells["X"], obs["sample"].to_numpy(str), obs["cluster"].to_numpy(str), "0")
cond = obs.groupby("sample")["condition"].first()
meta = pd.DataFrame({"condition": cond.loc[samples].to_numpy()}, index=samples)
X, names, coef = design_matrix(meta, "condition")
table = nb_de(np.round(counts), X, coef)
table.index = cells["genes"]
rows, curves = gsea(table.index, table["stat"], parse_gmt(open("hallmark.gmt").read()))
```

## Reading the results

- **Metrics** (top tiles): headline numbers; on demo data they include accuracy against the truth. Hover the **?**.
- **Plots**: drawn in the browser from the numbers; tables download as CSV.
- **Notes**: interpretation and warnings specific to the run.
- `result.json` (CLI/Python) holds everything, including parameters and whether the input was the demo.
