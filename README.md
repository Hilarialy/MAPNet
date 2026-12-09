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


## Requirements

- Python 3.8.13 (tested environment)
- Java, for running ClusterONE
- ClusterONE `cluster_one-1.0.jar`
- GeneHancer 5.22 GFF

Tested Python dependencies:

The pinned package versions are:

```text
anndata==0.8.0
numpy==1.23.4
pandas==1.5.1
polars==1.8.2
scanpy==1.9.1
scikit-learn==1.3.1
tqdm==4.63.0
networkx==3.1
scipy==1.10.1
statsmodels==0.13.4
natsort==8.2.0
```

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


The original batch workflow uses a cell-count column for every data set.
The expected column depends on the cell line:

| Cell line | `--cell_count_column` |
|---|---|
| HepG2 | `n_cells` |
| Jurkat | `n_cells` |
| K562 GWPS | `num_cells_filtered` |
| RPE1 | `num_cells_filtered` |

Example for HepG2 or Jurkat:

```bash
python run_cluster.py \
  --input_h5ad data/hepg2_normalized_bulk_01.h5ad \
  --output_dir results/hepg2 \
  --prefix hepg2 \
  --correlation spearman \
  --cell_count_column n_cells \
  --min_cells 10 \
  --cluster_one_jar /path/to/cluster_one-1.0.jar \
  --n_cpus 10
```

Example for K562 GWPS or RPE1:

```bash
python run_cluster.py \
  --input_h5ad data/K562_gwps_normalized_bulk_01.h5ad \
  --output_dir results/k562_gwps \
  --prefix k562_gwps \
  --correlation spearman \
  --cell_count_column num_cells_filtered \
  --min_cells 10 \
  --cluster_one_jar /path/to/cluster_one-1.0.jar \
  --n_cpus 10
```

To process every `.h5ad` file in a data directory, the original shell workflow
can be represented in Markdown as:

```bash
DATA_DIR="data"
OUTPUT_DIR="results/network"
SCRIPT="run_cluster.py"
CLUSTER_ONE_JAR="/path/to/cluster_one-1.0.jar"

mkdir -p "${OUTPUT_DIR}"

for h5ad in "${DATA_DIR}"/*.h5ad; do
  [[ -f "${h5ad}" ]] || continue

  basename="$(basename "${h5ad}" .h5ad)"
  prefix="$(echo "${basename}" | sed 's/_normalized_bulk.*//' | tr '[:upper:]' '[:lower:]')"

  case "${prefix}" in
    hepg2|jurkat)
      cell_count_col="n_cells"
      ;;
    *)
      cell_count_col="num_cells_filtered"
      ;;
  esac

  out_dir="${OUTPUT_DIR}/${prefix}"
  mkdir -p "${out_dir}"

  python "${SCRIPT}" \
    --input_h5ad "${h5ad}" \
    --output_dir "${out_dir}" \
    --prefix "${prefix}" \
    --correlation spearman \
    --cell_count_column "${cell_count_col}" \
    --min_cells 10 \
    --cluster_one_jar "${CLUSTER_ONE_JAR}"
done
```

### Stage 1 outputs

For a run with `--prefix rpe1 --top_n_edges 5`, the output directory contains:

```text
results/rpe1/
├── rpe1_hvg.txt
├── rpe1_pcor.edges          # or rpe1_spr.edges for Spearman
├── rpe1_filter.edges
├── rpe1_top5.edges
├── rpe1_top5.cluster
└── rpe1_top5.sort.cluster
```

- `*_hvg.txt`: selected highly variable genes
- `*_pcor.edges` / `*_spr.edges`: raw pairwise correlation results
- `*_filter.edges`: edges passing correlation and FDR thresholds
- `*_top*.edges`: graph after retaining the strongest edges per node
- `*_top*.cluster`: raw ClusterONE output
- `*_top*.sort.cluster`: sorted ClusterONE modules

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

### Stage 2 outputs

For a run with `--cell rpe1`, the output directory contains:

```text
results/rpe1/co_promoter_removal/
├── <target>.csv
├── ...
├── rpe1_genehancer_spr_summary.tsv
├── rpe1_co_promoter_genes.txt
└── rpe1_rmco_cluster.txt
```

- `<target>.csv`: GeneHancer/SPR score matrix for one filtered-network target
- `*_genehancer_spr_summary.tsv`: per-target scores and co-promoter decisions
- `*_co_promoter_genes.txt`: selected co-promoter perturbation identifiers
- `*_rmco_cluster.txt`: ClusterONE modules after removing co-promoters

The retained modules in `*_rmco_cluster.txt` are used for downstream module
annotation and for constructing the cluster annotation CSV required by
Stage 3.

## Stage 3: Assign core/peripheral roles

`module_core_peripheral_role.py` requires two inputs:

- a cluster annotation CSV with `cluster` and comma-separated `target` columns
- a network edge file with four tab-separated columns:
  `source`, `target`, `correlation`, and `p_value`

```bash
python module_core_peripheral_role.py \
  --cell rpe1 \
  --cluster-file annotations/rpe1_go_unified.csv \
  --edges-file results/rpe1/rpe1_spr.edges \
  --out results/rpe1/rpe1_roles.csv
```

### Role assignment

For each module, the script:

1. extracts edges whose two endpoints belong to the module;
2. retains the strongest `--top-k` percent of internal edges, with at least
   `--min-edges` edges;
3. computes each gene's sum of absolute strong-edge weights;
4. applies `log1p`, fits one- and two-component Gaussian mixture models, and
   selects the component count by BIC;
5. assigns the highest-mean component as `core`;
6. requires at least `--min-core-connections` strong connections for a
   `core` call.

The role-assignment parameters can be changed from the command line:

| Option | Description | Default |
|---|---|---|
| `--top-k` | Percentage of strongest internal edges retained | `40` |
| `--min-core-connections` | Minimum strong connections for a `core` call | `3` |
| `--min-edges` | Minimum strongest edges retained per module | `5` |

Target identifiers use the first three underscore-separated fields of the
original target names, consistent with the network edge identifiers.

### Stage 3 output

The output CSV contains four columns:

| Column | Description |
|---|---|
| `module_id` | Cluster/module identifier |
| `target_name` | Gene or target identifier |
| `role` | `core` or `peripheral` |
| `strong_weight_sum` | Sum of absolute weights for incident strong edges |

## Notes

- ClusterONE is an external dependency and must be downloaded separately.
- Very large `.h5ad` and `.edges` files are not stored in the repository.
- Pairwise correlation generation can be computationally intensive. Adjust
  `--n_cpus` according to the available CPU and memory resources.
