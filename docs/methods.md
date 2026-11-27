# Methods and validation

For each tool: the algorithm, its assumptions, and how it was checked on synthetic data with known ground truth.
All numbers below were measured by running the code (each tool's demo with default parameters unless stated; the
same checks with thresholds are in `tests/`). Synthetic data are built to satisfy each model's assumptions, so they
measure whether the implementation is right and show the method's behaviour; they do not predict accuracy on real
experiments.

## Synthetic data

- **Bulk** (`synth.make_bulk`): genes with log-normal means (median 60 counts), gene-wise dispersion
  alpha = (0.04 + 1.5 / mean) x lognormal(0, 0.35), sample size factors lognormal(0, 0.3), 10 % DE genes with
  |log2FC| = 0.8 + Exponential(0.7); counts drawn gamma-Poisson (negative binomial). Optional per-gene batch shifts
  (normal, SD in log2 units) and 30 pathway gene sets (4 built half from up genes, 3 from down genes, 23 random).
- **Normalisation demo** (`make_tpm_demo`): known transcript abundance and gene lengths (counts proportional to
  abundance x length), random depth, and a composition effect: 20 abundant genes 6x higher in group B.
- **Mixtures** (`make_mixtures`): 5 cell-type profiles, Dirichlet proportions, NB noise; the signature given to the
  tool is the true profile x lognormal(0, 0.35) noise.
- **Single-cell** (`synth_sc`): 6 types with 20 marker genes each (fold 1.6-5), 13 `MT-` genes, library sizes
  lognormal around 1500 UMIs, NB(alpha 0.15); 6 % damaged cells (20-45 % mito, 15-45 % of normal depth); 6 %
  heterotypic doublets (sum of two cells of different types). Conditions: 8 donors (4 + 4); each donor differs
  from the average by N(0, 0.25) (log scale) in a random 30 % of genes, the same in all its cells; 3 types, 40 genes with |log2FC| 1.2 in monocytes only. Trajectory: 700 cells, true time
  Beta(1.1, 1.1); a quarter of genes rising, falling (sigmoids) or transient (Gaussian bumps).
- **Spatial** (`synth_spatial`): 32 x 32 spot grid; 3 curved layers and a round nodule; 8 marker genes per domain
  (fold 1.4-2.2) and 10 linear-gradient genes (42 SVGs of 400); spot depth rising 1.86-fold from left to right.

## bulk_qc

Per sample: library size, genes with >= 1 count, share of the 20 most abundant genes, median Pearson correlation of
log2(CPM + 1) with the other samples. Flags: median correlation more than `nmads` MADs below the median; library size a
MAD outlier on the log scale **and** below 0.4 x the median. Demo (10 samples; sample 4 down-sampled to 12 %, sample 8
55 % replaced by another profile): both flagged, no other sample flagged.

## bulk_norm

CPM; TPM = (count / kb) rescaled to 1e6; median-of-ratios (Anders & Huber 2010) over genes expressed in all samples;
upper quartile of non-zero counts; library size; all scaled to geometric mean 1. Demo: worst ratio of estimated to
true size factor 1.011 (median-of-ratios), 1.024 (upper quartile), 1.584 (library size, biased by composition).
Spearman correlation of mean expression with true abundance: TPM 0.997, CPM 0.829 (length bias).

## sample_pca

log2(count / size factor + 1), the `n_top` most variable genes, PCA by SVD; Pearson correlation heatmap; silhouette
widths of metadata groups on PC1-PC2. Demo (4 + 4 samples, 2 batches, batch SD 0.35 log2): PC1 34 %, silhouette by
condition 0.55, by batch 0.18.

## de_nb (negative-binomial GLM)

1. Median-of-ratios size factors. 2. NB GLM log(mu) = log(s) + X beta fitted per gene by IRLS (vectorised over genes;
tiny ridge 1e-6 on non-intercept terms; coefficients clipped at +/-30 on the natural-log scale). 3. Gene-wise dispersion
maximising the Cox-Reid adjusted profile likelihood (Cox & Reid 1987, as in edgeR/DESeq2) on a 50-point log grid
then a 21-point refinement. 4. Trend alpha = a0 + a1 / mean fitted by a gamma-family GLM (identity link) with
iterative removal of outliers, as DESeq2's parametric fit. 5. Prior for log alpha: normal around the trend with
variance = (1.4826 x MAD of log residuals)^2 minus trigamma((m - p) / 2), floored at 0.25; MAP dispersion on the same
grid; genes more than 2 prior SDs above the trend keep their gene-wise value. 6. Refit; Wald z = beta / SE (SE from the
inverse Fisher information) or LRT against the model without the tested column (chi-squared, 1 df). 7. BH adjustment.

Not implemented (DESeq2 has them): Cook's-distance outlier replacement, independent filtering, the beta prior.

Validation (2000 genes, 4 vs 4, 198 DE): 141 called at FDR 0.05; precision 0.929, recall 0.662, observed FDR 0.071.
Among non-DE genes 5.2 % have p < 0.05 (calibrated null). Fitted trend a0 = 0.040, a1 = 1.98 (truth 0.04, 1.5).
Median |log(estimate / true dispersion)|: gene-wise 0.51, after shrinkage 0.25. LRT: precision 0.930, recall 0.667.
Without dispersion shrinkage: precision 0.720, recall 0.702, observed FDR 0.28 (anti-conservative), which is why
shrinkage matters with few replicates.

## lfc_shrink

Adaptive shrinkage (Stephens 2017): prior = point mass at 0 + zero-centred normals on a geometric grid of SDs
(factor sqrt 2, from min(SE)/10 to twice the largest excess |beta|); mixture weights by EM with a null-biased penalty
(prior count 10 on the null component); posterior means, SDs and local false sign rates. Option `normal`: one normal
prior with SD matched to the 95th percentile of |MLE| (DESeq2 2014). Demo (3 vs 3): RMSE of log2FC vs truth 1.226 ->
0.251; genes with mean count < 20: 2.38 -> 0.37; 90 genes with lfsr < 0.05, all truly DE. On pure noise
(500 N(0,1) estimates, SE 1) the median |posterior mean| is < 0.05 and no lfsr is below 0.05 (unit test).

## ora

One-sided hypergeometric test, universe = genes with a finite score; BH across sets. Matches
`scipy.stats.fisher_exact(alternative="greater")` to 1e-12 (unit test). Demo: up genes -> 4/4 planted up sets, 0
false; down genes -> 3/3.

## gsea

Weighted Kolmogorov-Smirnov running sum (weight p = 1), ES = maximum deviation; null from 1000 random gene sets of
the same size (gene-set permutation, as GSEA pre-ranked); p = (count of same-sign null |ES| >= |ES| + 1) / (n + 1);
NES = ES / mean same-sign null |ES|; BH across sets. Demo: all 7 planted sets significant with the right sign;
one unplanted random set (PATHWAY_25) also significant: random sets drawn from a list with 10 % DE genes sometimes
contain more DE genes than average. With p = 0 (classic KS) 7/7 and 0 extra. Random scores with 20 random sets give at
most one significant set (unit test). Gene-set permutation ignores inter-gene correlation (optimistic p-values).

## combat

Parametric ComBat (Johnson et al. 2007): least-squares fit of batch indicators + protected covariates, pooled variance,
standardisation, per-batch gamma-hat / delta-hat-squared, normal and inverse-gamma hyperpriors by moments, iterative
posterior means; `mean_only` option. Input log2 normalised counts of genes with mean count >= 5. Demo (12 samples,
batch SD 1 log2): silhouette by batch 0.659 -> -0.081, by condition 0.280 -> 0.743; correlation between planted and
estimated per-gene batch shifts 0.955. Refuses confounded designs and single-sample batches.

## deconv

Signature and bulk scaled to CPM; genes = union of the 50 most specific per type (largest log ratio to the mean of
other types); each gene divided by its mean signature level; NNLS (Lawson & Hanson) per sample; proportions
normalised to 1. Demo (12 mixtures, 5 types, noisy signature): RMSE 0.026, Pearson r 0.992.

## sc_qc

Total counts, detected genes, % mitochondrial; flags: log counts or log genes > `nmads` MADs below the median, %
mito > `nmads` MADs above it or > `max_mito`. Demo: 66 flagged; recall of damaged cells 1.00, precision 0.95.

## doublets

Scrublet-style: 2 simulated doublets per cell (sum of random pairs of raw counts), HVGs and PCA (10 PCs) fitted on
observed cells, kNN (k = 0.5 sqrt(n)) in the combined set, Scrublet's score formula, Otsu threshold on the simulated
scores. Demo (after QC, 72 doublets in 1200 cells): AUC 0.949; at the automatic threshold 59 called, recall 0.51,
precision 0.63. Doublets of similar types (T + NK) are hard; homotypic doublets are undetectable by design.

## hvg

vst: local linear regression (tricube weights, span 0.3, evaluated on 120 quantile points and interpolated) of
log10 variance on log10 mean of raw counts; standardised values clipped at sqrt(n); score = their variance.
dispersion: log(variance / mean) of normalised counts z-scored in 20 mean bins. Demo: 92 % of the 120 planted marker
genes among the top 300; 80 % of the top 120 are markers. Both flavours recover > 80 % (unit test).

## cluster

Normalise to 1e4 + log1p; 500 HVGs (vst); scale (clip 10); 15 PCs; 15-NN graph (exact, scikit-learn) with SNN
Jaccard weights; Louvain (networkx `louvain_communities`, resolution 0.6, seed 0). Leiden is not included: Louvain can
produce badly connected communities, which Leiden fixes. Demo: 6 clusters, ARI 0.981; resolution 1.5 gives 9
clusters, ARI 0.726 (over-clustering).

## embed

UMAP-lite: exact kNN, per-cell rho and sigma by binary search (weights sum to log2 k), fuzzy union, a and b fitted to
`min_dist`, 200 epochs of SGD with edges sampled by weight, 5 negative samples per edge, PCA initialisation,
gradient clipping at 4. t-SNE: scikit-learn (Barnes-Hut, PCA init, 500 iterations). Demo (15 PCs of the 6-type data):
UMAP-lite kNN preservation 0.32, 2-D silhouette 0.70; t-SNE 0.40 and 0.62 (silhouette in PC space 0.22). UMAP-lite is
simpler than umap-learn and gives similar-looking but not identical layouts.

## markers

Ranks per gene over all cells (ties averaged), U = rank sum - n1(n1+1)/2 for each group vs rest, normal approximation
with tie correction, AUC = U / (n1 n0), BH. AUC equals `sklearn.metrics.roc_auc_score` to 1e-9 (unit test). Demo
(Louvain clusters): all top-10 markers per cluster are planted markers of the cluster's majority type.

## annotate

Seurat AddModuleScore: genes binned into 24 expression bins; 50 control genes per set gene from the same bin; score =
mean(set) - mean(controls). Cluster level: argmax of cluster-mean scores; cell level: argmax per cell; below
`min_score` -> unassigned. Demo (GMT with 10 of 20 markers per type): accuracy 0.992 (cluster level), 0.971 (cell).

## pseudotime

PCA (300 HVGs, 15 PCs); kNN (k = 30) Gaussian kernel with local widths (distance to the k-th neighbour), symmetrised,
density-normalised (alpha = 1), symmetric conjugate eigendecomposition (scipy `eigsh`), right eigenvectors; DPT
distance from the root with weights lambda / (1 - lambda); dynamic genes by one-way ANOVA over 10 equal-count
pseudotime bins, BH. Demo: Spearman with true time 0.993 (the mapping is monotone but not linear); dynamic genes
precision 0.84, recall 1.00 (the test is circular: genes that define the trajectory are tested on it).

## pseudobulk

Sum of raw counts per (cell type, sample); samples with < `min_cells` cells dropped; `de_nb` pipeline with condition
as the only design term; compared with a cell-level Wilcoxon test on log-normalised values within the same type. Demo
(8 donors): monocytes precision 0.947, recall 0.900; false positives over all three types 2 (pseudobulk) vs 214
(cell-level), cell-level precision in monocytes 0.34. This reproduces the main finding of Squair et al. (2021).

## svg_moran

Row-normalised kNN weights (k = 6), Moran's I for all genes at once, one-sided permutation p (499 shuffles of spot
positions) and the normal-approximation z (Cliff & Ord moments), BH on permutation p. Demo: 38 SVGs called; precision
0.921, recall 0.833; BH on the normal-approximation p gives precision 0.787 (low-count genes are not normal). Without
normalisation precision 0.115 (366 genes called) because depth varies across the section. Unit test: a gradient field
has I > 0.8; pure noise has mean I within 0.03 of 0 and < 15 % of p-values below 0.05.

## spatial_domains

Normalise, 300 HVGs, 15 PCs; smoothing h <- (1 - alpha) h + alpha W h repeated `n_iter` times (W = 6-NN, row
normalised); k-means (10 starts); domains matched to the truth by the Hungarian algorithm for display. Demo: ARI 0.689
without smoothing, 0.800 with alpha 0.5 and 3 rounds; most remaining errors are inner-layer spots near the nodule
assigned to the nodule.

## Count noise explorer (web page)

Browser simulation: gamma (Marsaglia & Tsang 2000) and Poisson samplers, NB = Poisson(gamma); power by simulating
two-group experiments and a Wald test on log means with known dispersion. `nbsim.test.mjs` checks the sampler's mean
(within 3 %) and variance (within 10 %) and the false-positive rate at no change (2-9 %).

## References

- Anders S. & Huber W. (2010) Genome Biology 11:R106.
- Benjamini Y. & Hochberg Y. (1995) J. R. Stat. Soc. B 57:289-300.
- Blondel V.D. et al. (2008) J. Stat. Mech. P10008.
- Cliff A.D. & Ord J.K. (1981) Spatial Processes: Models and Applications. Pion.
- Coifman R.R. & Lafon S. (2006) Applied and Computational Harmonic Analysis 21:5-30.
- Cox D.R. & Reid N. (1987) Parameter orthogonality and approximate conditional inference. J. R. Stat. Soc. B
  49:1-39.
- Crowell H.L. et al. (2020) Nature Communications 11:6077.
- Haghverdi L., Buettner F. & Theis F.J. (2015) Bioinformatics 31:2989-2998.
- Haghverdi L. et al. (2016) Nature Methods 13:845-848.
- Johnson W.E., Li C. & Rabinovic A. (2007) Biostatistics 8:118-127.
- Love M.I., Huber W. & Anders S. (2014) Genome Biology 15:550.
- Marsaglia G. & Tsang W.W. (2000) A simple method for generating gamma variables. ACM Trans. Math. Softw.
  26:363-372.
- McInnes L., Healy J. & Melville J. (2018) arXiv:1802.03426.
- Moran P.A.P. (1950) Biometrika 37:17-23.
- Robinson M.D., McCarthy D.J. & Smyth G.K. (2010) Bioinformatics 26:139-140.
- Squair J.W. et al. (2021) Nature Communications 12:5692.
- Stephens M. (2017) Biostatistics 18:275-294.
- Stuart T. et al. (2019) Cell 177:1888-1902.
- Subramanian A. et al. (2005) PNAS 102:15545-15550.
- Traag V.A., Waltman L. & van Eck N.J. (2019) Scientific Reports 9:5233.
- van der Maaten L. & Hinton G. (2008) JMLR 9:2579-2605.
- Wolock S.L., Lopez R. & Klein A.M. (2019) Cell Systems 8:281-291.
