# MAPNet

MAPNet provides a three-stage workflow for constructing perturbation-response
gene networks, removing co-promoter perturbations, and assigning
core/peripheral roles to genes within network modules:

1. `run_cluster.py` selects highly variable genes, computes pairwise
   correlations, builds a filtered gene network, and identifies modules with
   ClusterONE.
2. `remove_co_promoter_upload.py` uses GeneHancer promoter relationships, SPR
   correlations, and knockdown measurements to identify and remove
   co-promoter perturbations from the network modules.
3. `module_core_peripheral_role.py` identifies strong within-module edges and
   assigns each gene a `core` or `peripheral` role using a Gaussian mixture
   model selected by BIC.

## Stage 1: Build gene network modules

`run_cluster.py` takes a normalized bulk `.h5ad` file and runs the complete
network-construction and clustering workflow.

```bash
python run_cluster.py \
  --input_h5ad data/rpe1_normalized_bulk_01.h5ad \
  --output_dir results/rpe1 \
  --prefix rpe1 \
  --correlation spearman \
  --cell_count_column num_cells_filtered \
  --min_cells 10 \
  --cluster_one_jar /path/to/cluster_one-1.0.jar \
  --n_cpus 10
```

The input `.h5ad` file should contain:

- `var.clean_mean` and `var.clean_std` for highly variable gene selection
- `obs.pct_expr` for perturbation-sample filtering
- optionally, a per-perturbation cell-count column specified with
  `--cell_count_column`

## Stage 2: Remove co-promoter genes

`remove_co_promoter_upload.py` identifies perturbations whose network partners
are better explained by shared GeneHancer promoter regulation than by their
direct SPR edge. It writes the co-promoter list and a module file with those
perturbations removed.

The script requires:

- a normalized bulk `.h5ad` file for mapping target names to Ensembl IDs;
- the raw pairwise SPR edge file from Stage 1;
- the filtered SPR network from Stage 1;
- a knockdown-expression CSV indexed by `gene_id`;
- the sorted ClusterONE module file from Stage 1;
- a GeneHancer GFF file and a gene-symbol-to-Ensembl mapping table.

```bash
python remove_co_promoter_upload.py \
  --cell rpe1 \
  --bulk-h5ad /path/to/rpe1_normalized_bulk_01.h5ad \
  --spr-edges results/rpe1/rpe1_spr.edges \
  --filter-edges results/rpe1/rpe1_filter.edges \
  --kd-csv /path/to/rpe1_all_kd.csv \
  --cluster-file results/rpe1/rpe1_top5.sort.cluster \
  --outdir results/rpe1/co_promoter_removal \
  --genehancer-gff /path/to/GeneHancer_v5.22.gff \
  --gene-mapping /path/to/GeneHancer_gene_to_ensembl.corrected.tsv
```

The default `--kd-threshold 0.7` requires residual expression below 70%,
equivalent to a knockdown efficiency above 30%. A lower threshold is stricter.

Co-promoter removal writes `${outdir}/${cell}_rmco_cluster.txt`, which is used
directly as the input to Stage 3.

## Stage 3: Assign core/peripheral roles

`module_core_peripheral_role.py` requires two inputs:

- a `*_rmco_cluster.txt` file containing one module per line, with target
  identifiers separated by tabs and no header row
- a network edge file with four tab-separated columns and no header row:
  `source`, `target`, `correlation`, and `p_value`

Each module receives a 0-based identifier from its line number in the cluster
file.

```bash
python module_core_peripheral_role.py \
  --cell rpe1 \
  --cluster-file results/rpe1/co_promoter_removal/rpe1_rmco_cluster.txt \
  --edges-file results/rpe1/rpe1_spr.edges \
  --out results/rpe1/rpe1_roles.csv
```
