"""Tool modules. Importing this package registers every tool (see registry.py), in display order.

- bulk.py        bulk_qc, bulk_norm, sample_pca
- bulk_de.py     de_nb, lfc_shrink
- enrich.py      ora, gsea
- bulk_adv.py    combat, deconv
- sc_prep.py     sc_qc, doublets, hvg
- sc_cluster.py  cluster, embed, markers, annotate
- sc_adv.py      pseudotime, pseudobulk
- spatial.py     svg_moran, spatial_domains
- _common.py     shared input checks (not a tool)
"""
from . import bulk, bulk_de, enrich, bulk_adv, sc_prep, sc_cluster, sc_adv, spatial  # noqa: F401
