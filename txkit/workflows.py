"""Worked workflows: which tools to chain for a common task, and why (shown on the Workflows page).

Each workflow: id, title, goal (one sentence), roles (job titles that do this work), steps [{tool, why}].
Every `tool` must be a registered tool id (checked by tests/test_registry.py).
"""
WORKFLOWS = [
    {"id": "bulk-de-study", "title": "Bulk RNA-seq differential expression study",
     "goal": "From a count matrix to a list of changed genes and pathways, with the checks reviewers expect.",
     "roles": ["Computational biologist", "Bioinformatics scientist (transcriptomics)", "Translational scientist"],
     "steps": [
         {"tool": "bulk_qc", "why": "Find failed libraries, contaminated or swapped samples before anything else."},
         {"tool": "bulk_norm", "why": "Understand depth and composition; get size factors (median-of-ratios)."},
         {"tool": "sample_pca", "why": "Do replicates cluster? Is there a batch effect that must enter the design?"},
         {"tool": "de_nb", "why": "Negative-binomial GLM per gene with shrunken dispersions; BH FDR control. "
                                 "Add batch as a covariate if PCA showed one."},
         {"tool": "lfc_shrink", "why": "Stable fold changes for ranking, plots and choosing validation targets."},
         {"tool": "gsea", "why": "Pathway-level interpretation using the whole ranking (Wald statistic)."},
         {"tool": "ora", "why": "Complementary check: which pathways are over-represented among significant genes."}]},
    {"id": "batch-and-composition", "title": "Batch effects and cell composition in bulk data",
     "goal": "Separate technical batch effects and cell-type composition changes from real expression changes.",
     "roles": ["Translational scientist", "Bioinformatics scientist (transcriptomics)", "Computational biologist"],
     "steps": [
         {"tool": "sample_pca", "why": "See whether samples group by processing batch."},
         {"tool": "combat", "why": "Remove the batch effect for visualisation and clustering, protecting the "
                                   "condition."},
         {"tool": "deconv", "why": "Estimate cell-type proportions from a single-cell signature: a composition "
                                   "shift can masquerade as differential expression."},
         {"tool": "de_nb", "why": "Final test on raw counts with batch as a covariate (not on ComBat output)."}]},
    {"id": "sc-annotated-clusters", "title": "Single-cell: from counts to annotated clusters",
     "goal": "Turn a droplet single-cell count matrix into clean, clustered and named cell types.",
     "roles": ["Single-cell data scientist", "Computational biologist", "Bioinformatics scientist (transcriptomics)"],
     "steps": [
         {"tool": "sc_qc", "why": "Remove damaged cells and empty droplets (low counts, high mitochondrial %)."},
         {"tool": "doublets", "why": "Remove heterotypic doublets that would form fake intermediate clusters."},
         {"tool": "hvg", "why": "Normalise and keep the genes that carry cell-type information."},
         {"tool": "cluster", "why": "PCA, kNN/SNN graph and Louvain communities."},
         {"tool": "embed", "why": "UMAP or t-SNE map for looking at clusters and genes (visual only)."},
         {"tool": "markers", "why": "Genes that define each cluster (AUC, Wilcoxon)."},
         {"tool": "annotate", "why": "Name clusters by scoring known marker sets; check against the marker table."}]},
    {"id": "sc-trajectory", "title": "Single-cell trajectory analysis",
     "goal": "Order cells along a differentiation process and find genes that switch on, off or transiently.",
     "roles": ["Single-cell data scientist", "Computational biologist"],
     "steps": [
         {"tool": "sc_qc", "why": "Clean cells first: damaged cells and doublets distort trajectories."},
         {"tool": "hvg", "why": "Genes that vary along the process are among the HVGs."},
         {"tool": "embed", "why": "Check by eye that cells form a continuum rather than separate clusters."},
         {"tool": "pseudotime", "why": "Diffusion map + DPT from a biologically chosen root; dynamic genes."}]},
    {"id": "sc-conditions", "title": "Comparing conditions in single-cell data (pseudobulk)",
     "goal": "Find genes that respond to a treatment or disease within each cell type, with donors as replicates.",
     "roles": ["Single-cell data scientist", "Translational scientist", "Bioinformatics scientist (transcriptomics)"],
     "steps": [
         {"tool": "sc_qc", "why": "QC per sample."},
         {"tool": "cluster", "why": "Cluster all samples together so labels are consistent."},
         {"tool": "annotate", "why": "Give every cell a cell-type label."},
         {"tool": "pseudobulk", "why": "Sum counts per donor and cell type; NB GLM with donors as replicates. "
                                       "Compare with the inflated cell-level test."},
         {"tool": "gsea", "why": "Pathways behind the response (export the pseudobulk table with a .gmt)."}]},
    {"id": "spatial", "title": "Spatial transcriptomics: genes and domains",
     "goal": "Find spatially patterned genes and divide a tissue section into domains.",
     "roles": ["Computational biologist", "Single-cell data scientist", "Bioinformatics scientist (transcriptomics)"],
     "steps": [
         {"tool": "sc_qc", "why": "Spot QC: very low-count spots are often outside the tissue."},
         {"tool": "svg_moran", "why": "Moran's I with permutations on normalised data: which genes have patterns?"},
         {"tool": "spatial_domains", "why": "Cluster spots with neighbourhood smoothing into tissue domains."},
         {"tool": "markers", "why": "Genes that define each domain (use the domain labels as `groupby`)."}]},
]
