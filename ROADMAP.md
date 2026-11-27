# Transcriptomics Toolkit: Roadmap

## Done
- [x] Tool registry, CLI, web app (tool pages with tooltips and help), static demo site, tests (template)
- [x] Input kinds `bulk`, `cells`, `ranked` (CSV/TSV or ZIP with metadata, GMT gene sets, signature)
- [x] Synthetic NB data with ground truth: bulk (DE, dispersions, batches, composition, gene lengths, mixtures),
      single-cell (types, markers, damaged cells, doublets, donors x conditions, trajectory), spatial (domains, SVGs)
- [x] Bulk: `bulk_qc`, `bulk_norm`, `sample_pca`, `de_nb` (NB GLM, dispersion shrinkage, Wald/LRT), `lfc_shrink` (ash)
- [x] Enrichment: `ora`, `gsea`; batch and composition: `combat`, `deconv`
- [x] Single-cell: `sc_qc`, `doublets`, `hvg`, `cluster` (Louvain), `embed` (UMAP-lite, t-SNE), `markers`, `annotate`
- [x] `pseudotime` (diffusion maps + DPT), `pseudobulk`; spatial: `svg_moran`, `spatial_domains`
- [x] 6 workflows, 70-term glossary, count-noise explorer page, field background and icon
- [x] README, usage guide, methods with measured validation; per-area quantitative tests

## Next
- [ ] Sparse-matrix support (scipy.sparse) and a 10x `.mtx` / `.h5ad` reader (optional anndata) for real-size data
- [ ] DESeq2 extras: Cook's distance outliers, independent filtering, multi-level contrasts
- [ ] Leiden clustering (refinement step) when an implementation that gives connected communities is available
- [ ] Sample-permutation GSEA for designs with >= 7 samples per group
- [ ] Differential abundance of cell types between conditions (e.g. per-sample proportions + GLM)

## Ideas
- [ ] ComBat-seq (count-based batch correction) and RUV-style unwanted-variation factors
- [ ] RNA velocity teaching demo (spliced/unspliced synthetic counts)
- [ ] Ligand-receptor co-expression scoring between cell types
- [ ] Branching trajectories (PAGA-style cluster graph)
- [ ] Spot deconvolution for spatial data with the single-cell signature (reuse `core_deconv`)
