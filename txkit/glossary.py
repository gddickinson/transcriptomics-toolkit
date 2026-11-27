"""Glossary shown on the Glossary page and used for tooltips on terms (keep entries one or two sentences)."""
GLOSSARY = {
    "Count matrix": "Table of how many sequencing reads (bulk) or UMIs (single-cell) were assigned to each gene in "
                    "each sample or cell. The raw input of every RNA-seq analysis.",
    "Library size": "Total counts of a sample or cell (its sequencing depth). Must be corrected for before comparing "
                    "samples.",
    "Size factor": "A per-sample scaling number that makes counts comparable between samples (DESeq2: median of "
                   "ratios to a pseudo-reference).",
    "CPM": "Counts per million: counts divided by library size x 1e6. Corrects for depth only.",
    "TPM": "Transcripts per million: counts divided by gene length (kb), then scaled to sum to 1e6 per sample. "
           "Compares genes within a sample.",
    "Median-of-ratios": "DESeq2's normalisation: each sample's size factor is the median over genes of its count "
                        "divided by the gene's geometric mean across samples. Robust to a few very changed genes.",
    "Composition bias": "When a few genes take a large share of reads in some samples, all other genes look lower "
                        "after library-size scaling even though they did not change.",
    "Negative binomial": "Count distribution with variance mu + alpha mu^2: Poisson counting noise plus extra "
                         "biological variability between replicates.",
    "Dispersion": "alpha in the negative-binomial model: the squared coefficient of variation of a gene's true "
                  "expression between biological replicates (0.01 = 10 % variation).",
    "GLM": "Generalised linear model: links the expected count to sample variables (condition, batch) through a log "
           "link, fitted per gene.",
    "Design matrix": "The table of 0/1 (or numeric) columns that encodes each sample's condition and covariates in "
                     "a GLM.",
    "Empirical Bayes": "Estimating a prior from all genes at once and using it to stabilise each gene's estimate "
                       "(dispersion shrinkage, ComBat, ash).",
    "Shrinkage": "Pulling noisy per-gene estimates toward a common value (a trend or zero) in proportion to their "
                 "uncertainty.",
    "Wald test": "Tests a coefficient by dividing its estimate by its standard error (z statistic).",
    "LRT": "Likelihood-ratio test: compares the fit of the full model with a reduced model without the tested "
           "term (chi-squared statistic).",
    "Fold change": "Ratio of expression between conditions; usually reported as log2 (1 = doubled, -1 = halved).",
    "p-value": "Probability of a result at least this extreme if the gene did not change. Not the probability "
               "that the gene is unchanged.",
    "FDR": "False discovery rate: the expected fraction of false positives among the genes you call significant.",
    "Benjamini-Hochberg": "The standard FDR procedure: adjusted p = p x m / rank, made monotone. Calling padj < 0.05 "
                          "keeps the expected FDR at 5 %.",
    "Precision": "Of the genes (or cells) called positive, the fraction that are truly positive (1 - observed FDR).",
    "Recall": "Of the truly positive genes, the fraction that were found (also called power or sensitivity).",
    "lfsr": "Local false sign rate: posterior probability that the sign of an estimated fold change is wrong.",
    "Volcano plot": "Each gene as a point: fold change (x) against -log10 adjusted p (y).",
    "MA plot": "Each gene as a point: mean expression (x, 'A') against log fold change (y, 'M').",
    "PCA": "Principal component analysis: rotates the data so the first axes capture the most variance.",
    "Silhouette": "For each point, how much closer it is to its own group than to the nearest other group (-1..1); "
                  "averaged to score a grouping.",
    "Batch effect": "Systematic technical differences between groups of samples processed separately (day, kit, "
                    "lane, site).",
    "ComBat": "Empirical-Bayes method that removes additive and multiplicative batch effects per gene.",
    "Gene set": "A named list of genes sharing a function or pathway (GO term, MSigDB hallmark, marker list).",
    "GMT": "Gene Matrix Transposed file: one gene set per line, tab-separated name, description and genes.",
    "ORA": "Over-representation analysis: hypergeometric test for more set members among hit genes than chance.",
    "Hypergeometric test": "Probability of drawing at least k set members when drawing n genes without replacement "
                           "from N genes of which K are in the set (one-sided Fisher's exact test).",
    "GSEA": "Gene-set enrichment analysis: tests whether a set's genes sit toward the top or bottom of a ranked "
            "list, using a running-sum statistic.",
    "NES": "Normalised enrichment score: GSEA's ES divided by the mean ES of random sets of the same size and sign.",
    "Leading edge": "The members of a gene set that appear before the running-sum peak: the genes driving the "
                    "enrichment.",
    "UMI": "Unique molecular identifier: a random barcode on each captured mRNA, so PCR copies are counted once.",
    "Mitochondrial fraction": "Share of a cell's counts from mitochondrial genes; high values mark broken cells "
                              "that lost cytoplasmic mRNA.",
    "MAD": "Median absolute deviation: a robust spread estimate (x 1.4826 ~ standard deviation) used for outlier "
           "thresholds.",
    "Doublet": "A droplet that captured two cells; its profile looks like a mixture and can form fake clusters.",
    "Empty droplet": "A droplet with no cell, containing only ambient RNA: very low counts.",
    "log1p": "log(1 + x): the usual transform of normalised single-cell counts (keeps zeros at zero).",
    "HVG": "Highly variable gene: more variable across cells than its mean expression predicts; carries cell-type "
           "information.",
    "kNN graph": "Graph linking each cell to its k most similar cells (in PC space); the basis of clustering, UMAP "
                 "and diffusion maps.",
    "SNN": "Shared nearest neighbours: weighting a kNN edge by how many neighbours the two cells share.",
    "Louvain": "Community-detection algorithm that groups graph nodes to maximise modularity; used for clustering "
               "cells.",
    "Leiden": "An improved Louvain algorithm (Traag et al. 2019) that guarantees connected communities.",
    "Modularity": "How many more edges fall inside communities than expected in a random graph with the same "
                  "degrees. Resolution scales the expected part.",
    "ARI": "Adjusted Rand index: agreement between two partitions corrected for chance (1 = identical, 0 = random).",
    "UMAP": "Uniform Manifold Approximation and Projection: a 2-D layout that keeps kNN neighbours together.",
    "t-SNE": "t-distributed stochastic neighbour embedding: a 2-D layout matching neighbour probabilities.",
    "Perplexity": "t-SNE's effective number of neighbours per point.",
    "Marker gene": "A gene expressed specifically in one cell type or cluster.",
    "AUC": "Area under the ROC curve: probability a random positive scores higher than a random negative (0.5 = "
           "useless, 1 = perfect).",
    "Wilcoxon rank-sum test": "Non-parametric test comparing two groups by the ranks of their values (also "
                              "Mann-Whitney U).",
    "Module score": "Average expression of a gene set in a cell minus that of expression-matched control genes.",
    "Pseudotime": "A cell's position along a continuous process (e.g. differentiation), inferred from expression, "
                  "measured from a root cell.",
    "Diffusion map": "Embedding from the eigenvectors of a random-walk transition matrix between cells; smooth "
                     "coordinates along trajectories.",
    "DPT": "Diffusion pseudotime: distance from the root summed over random walks of all lengths.",
    "Pseudobulk": "Summing single-cell counts per sample and cell type so samples, not cells, are the replicates.",
    "Pseudoreplication": "Treating non-independent measurements (cells of one donor) as independent replicates, "
                         "which inflates false positives.",
    "Deconvolution": "Estimating the cell-type proportions that make up a bulk sample.",
    "NNLS": "Non-negative least squares: least-squares fit with all coefficients >= 0.",
    "Signature matrix": "Genes x cell types table of reference expression used for deconvolution.",
    "Spatial transcriptomics": "Measuring expression with its position in a tissue section (spots or single cells).",
    "Spot": "One capture area in spot-based spatial methods (55 um on Visium, several cells).",
    "Moran's I": "Spatial autocorrelation statistic: near 0 = no pattern, positive = neighbours alike.",
    "SVG": "Spatially variable gene: a gene whose expression has a spatial pattern.",
    "Permutation test": "Significance by comparing the statistic with its values after shuffling labels or "
                        "positions many times.",
    "Spatial domain": "A contiguous tissue region with a shared expression profile (a layer, a tumour nest).",
    "Ground truth": "The known correct answer for synthetic data, used to measure how well a method works.",
}
