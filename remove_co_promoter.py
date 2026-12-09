#!/usr/bin/env python3
"""Identify and remove co-promoter genes from SPR network clusters.

The script performs the complete workflow for one cell line:

1. Build the GeneHancer promoter co-occurrence network.
2. Write one GeneHancer/SPR score matrix per filtered-network gene.
3. Identify co-promoter genes with the original score and knockdown rules.
4. Remove co-promoter genes from the input ClusterONE clusters.

Example
-------
python remove_co_promoter_upload.py \
    --cell rpe1 \
    --bulk-h5ad /path/to/rpe1_normalized_bulk_01.h5ad \
    --spr-edges /path/to/rpe1_spr.edges \
    --filter-edges /path/to/rpe1_filter.edges \
    --kd-csv /path/to/rpe1_all_kd.csv \
    --cluster-file /path/to/rpe1_top5.sort.cluster \
    --outdir /path/to/output
"""

import argparse
from pathlib import Path

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm


DEFAULT_GENEHANCER_GFF = "/path/to/GeneHancer_v5.22.gff"
DEFAULT_GENE_MAPPING = "/path/to/GeneHancer_gene_to_ensembl.corrected.tsv"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate GeneHancer/SPR co-promoter scores, identify "
            "co-promoters, and remove them from network clusters."
        )
    )
    parser.add_argument("--cell", required=True, help="Cell-line label.")
    parser.add_argument(
        "--bulk-h5ad",
        required=True,
        help="Bulk h5ad file used for target-to-Ensembl mapping.",
    )
    parser.add_argument(
        "--spr-edges",
        required=True,
        help="SPR edge table with source, target, correlation and p-value.",
    )
    parser.add_argument(
        "--filter-edges",
        required=True,
        help="Six-column filtered SPR network (weight is column 5).",
    )
    parser.add_argument(
        "--kd-csv",
        required=True,
        help="Perturbation knockdown table indexed by gene_id.",
    )
    parser.add_argument(
        "--cluster-file",
        required=True,
        help="Input ClusterONE cluster file with tab-separated gene names.",
    )
    parser.add_argument(
        "--outdir",
        required=True,
        help=(
            "Output directory for score matrices, the co-promoter list and "
            "the filtered cluster file."
        ),
    )
    parser.add_argument(
        "--genehancer-gff",
        default=DEFAULT_GENEHANCER_GFF,
        help="GeneHancer GFF file (default: %(default)s).",
    )
    parser.add_argument(
        "--gene-mapping",
        default=DEFAULT_GENE_MAPPING,
        help="Gene symbol to Ensembl mapping table (default: %(default)s).",
    )
    parser.add_argument(
        "--feature-name",
        default="Promoter",
        help="GeneHancer feature name to select (default: %(default)s).",
    )
    parser.add_argument(
        "--feature-match",
        choices=("contains", "exact"),
        default="contains",
        help=(
            "Match feature names by substring or exact equality "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of strongest filter-network neighbours per gene.",
    )
    parser.add_argument(
        "--kd-threshold",
        type=float,
        default=0.7,
        help=(
            "Maximum residual expression ratio allowed after knockdown. "
            "A candidate is accepted only when the matching KD value is "
            "strictly below this threshold and the partner mean score is "
            "above the direct-edge mean. The default 0.7 means residual "
            "expression must be below 70%%, equivalent to a knockdown "
            "efficiency above 30%%. A lower value is stricter "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--min-shared-partners",
        type=int,
        default=2,
        help=(
            "Minimum shared GeneHancer/SPR partners that flags a gene as a "
            "co-promoter without the knockdown test (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=3,
        help=(
            "Minimum number of genes retained in an output cluster "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--name-key-parts",
        default="0:3",
        help=(
            "Underscore-delimited obs_names slice used as the node-name key "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--obs-column",
        default=None,
        help=(
            "Optional h5ad obs column containing target names. By default, "
            "use 'gene_transcript' when present, otherwise use obs_names."
        ),
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars.",
    )
    return parser.parse_args()


def build_genehancer_overlap(
    gff_path,
    mapping_path,
    feature_name,
    feature_match,
    progress=True,
):
    """Build Ensembl ID -> GeneHancer partner IDs and ID -> symbol maps."""
    print("[1/5] Building GeneHancer promoter network ...")
    need_cols = {"feature name", "attributes"}
    genehancer = pd.read_csv(
        gff_path,
        sep="\t",
        usecols=lambda column: column in need_cols,
        dtype=str,
    )
    missing_cols = need_cols.difference(genehancer.columns)
    if missing_cols:
        missing_text = ", ".join(sorted(missing_cols))
        raise ValueError(
            f"{gff_path} is missing columns: {missing_text}"
        )

    if feature_match == "exact":
        selected = genehancer[genehancer["feature name"] == feature_name]
    else:
        selected = genehancer[
            genehancer["feature name"].str.contains(
                feature_name,
                case=True,
                na=False,
                regex=False,
            )
        ]

    adjacency = {}
    for attributes in tqdm(
        selected["attributes"],
        desc="  GeneHancer promoters",
        disable=not progress,
    ):
        genes = [
            token.partition("=")[2]
            for token in attributes.split(";")
            if token.startswith("connected_gene=")
        ]
        for index, gene in enumerate(genes):
            neighbours = adjacency.setdefault(gene, {})
            for partner in genes[index + 1:]:
                neighbours[partner] = None
                adjacency.setdefault(partner, {})[gene] = None

    mapping = pd.read_table(mapping_path, dtype=str)
    required = {"input_gene", "ensembl_id"}
    missing_mapping_cols = required.difference(mapping.columns)
    if missing_mapping_cols:
        raise ValueError(
            f"{mapping_path} is missing columns: "
            f"{', '.join(sorted(missing_mapping_cols))}"
        )
    mapping = mapping.drop_duplicates(subset="input_gene")
    mapping = mapping.dropna(subset=["ensembl_id"])
    symbol_to_id = dict(mapping[["input_gene", "ensembl_id"]].values)
    id_to_symbol = {
        ensembl_id: symbol
        for symbol, ensembl_id in symbol_to_id.items()
    }

    overlap = {}
    for gene, neighbours in adjacency.items():
        ensembl_id = gene if "ENSG" in gene else symbol_to_id.get(gene)
        if not ensembl_id:
            continue
        partners = []
        for partner in neighbours:
            partner_id = (
                partner if "ENSG" in partner else symbol_to_id.get(partner)
            )
            if partner_id:
                partners.append(partner_id)
        # Match the original analysis when multiple names map to one ID.
        overlap[ensembl_id] = partners

    print(
        f"  {len(selected)} promoter records; "
        f"{len(overlap)} mapped Ensembl IDs"
    )
    return overlap, id_to_symbol


def load_bulk_metadata(h5ad_path, name_key_parts, obs_column=None):
    """Read target-name mappings and var names from a bulk h5ad file."""
    try:
        start, end = [int(value) for value in name_key_parts.split(":")]
    except (TypeError, ValueError):
        raise ValueError(
            "--name-key-parts must use a Python-style slice such as 0:3"
        )
    if start < 0 or end <= start:
        raise ValueError(
            "--name-key-parts must use non-negative start and end values"
        )

    data = ad.read_h5ad(h5ad_path, backed="r")
    try:
        if obs_column is None and "gene_transcript" in data.obs.columns:
            obs_column = "gene_transcript"

        if obs_column is None:
            source_names = data.obs_names
            source_label = "obs_names"
        else:
            if obs_column not in data.obs.columns:
                raise ValueError(
                    f"obs column {obs_column!r} is absent from {h5ad_path}"
                )
            source_names = data.obs[obs_column].astype(str)
            source_label = f"obs[{obs_column!r}]"

        name_to_id = {}
        for obs_name in source_names:
            parts = str(obs_name).split("_")
            key = "_".join(parts[start:end])
            name_to_id[key] = parts[-1]
        var_names = set(data.var_names.astype(str))
    finally:
        if data.file is not None:
            data.file.close()

    print(
        f"  {len(name_to_id)} target mappings from {source_label}; "
        f"{len(var_names)} h5ad variables"
    )
    return name_to_id, var_names


def load_filter_graph(path):
    """Load the six-column filtered network as an undirected graph."""
    edges = pl.read_csv(
        path,
        separator="\t",
        has_header=False,
        new_columns=[
            "source",
            "target",
            "signed_weight",
            "pval",
            "padj",
            "weight",
        ],
    )
    edges = edges.filter(
        ~pl.col("source").str.contains("non")
        & ~pl.col("target").str.contains("non")
    ).select(["source", "target", "weight"])

    graph = nx.Graph()
    graph.add_weighted_edges_from(edges.iter_rows())
    print(
        f"  filter network: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges"
    )
    return graph


def collect_gene_jobs(
    graph,
    name_to_id,
    overlap,
    top_n,
    progress=True,
):
    """Collect top neighbours and the SPR pairs required for each matrix."""
    print("[2/5] Selecting top filter-network neighbours ...")
    jobs = []
    missing_ids = []
    top_names = set()
    required_pairs = set()

    for gene in tqdm(
        graph.nodes,
        desc="  Select top edges",
        disable=not progress,
    ):
        ensembl_id = name_to_id.get(gene.replace(";", ","))
        if ensembl_id not in overlap:
            missing_ids.append(gene)
            continue

        top_edges = sorted(
            graph.edges(gene, data="weight"),
            key=lambda edge: edge[-1],
            reverse=True,
        )[:top_n]
        if not top_edges:
            continue

        neighbours = [edge[1] for edge in top_edges]
        partners = overlap[ensembl_id]
        top_names.update(neighbours)
        for neighbour in neighbours:
            for partner in partners:
                required_pairs.add((neighbour, partner))
        jobs.append(
            {
                "gene": gene,
                "ensembl_id": ensembl_id,
                "neighbours": neighbours,
                "partners": partners,
            }
        )

    print(
        f"  {len(jobs)} score matrices; {len(required_pairs)} unique "
        "(neighbour, GeneHancer partner) pairs"
    )
    if missing_ids:
        preview = ", ".join(missing_ids[:5])
        suffix = " ..." if len(missing_ids) > 5 else ""
        print(
            f"  warning: skipped {len(missing_ids)} genes without a mapped "
            f"GeneHancer ID: {preview}{suffix}"
        )
    return jobs, top_names, required_pairs


def build_spr_profile(spr_path, name_to_id, top_names, required_pairs):
    """Aggregate maximum SPR weights for all required partner pairs."""
    print("[3/5] Aggregating SPR correlations ...")
    if not required_pairs:
        return {}

    spr = pl.scan_csv(
        spr_path,
        separator="\t",
        has_header=False,
        new_columns=["source_raw", "target_raw", "corr", "pval"],
    ).with_columns(
        [
            pl.col("source_raw")
            .str.split("_")
            .list.slice(0, 3)
            .list.join("_")
            .alias("source"),
            pl.col("target_raw")
            .str.split("_")
            .list.slice(0, 3)
            .list.join("_")
            .alias("target"),
            pl.col("corr").abs().alias("weight"),
        ]
    )
    spr = spr.with_columns(
        [
            pl.col("source").replace(name_to_id).alias("source_id"),
            pl.col("target").replace(name_to_id).alias("target_id"),
        ]
    )

    top_nodes = pl.DataFrame({"node": sorted(top_names)})
    incident = spr.filter(
        pl.col("source").is_in(top_nodes["node"])
        | pl.col("target").is_in(top_nodes["node"])
    )

    # Each edge contributes both of its endpoints for either incident node.
    hits = incident.select(
        pl.concat_list(
            [
                pl.struct(
                    [
                        pl.col("source").alias("node"),
                        pl.col("target_id").alias("adjacent_id"),
                        pl.col("weight"),
                    ]
                ),
                pl.struct(
                    [
                        pl.col("source").alias("node"),
                        pl.col("source_id").alias("adjacent_id"),
                        pl.col("weight"),
                    ]
                ),
                pl.struct(
                    [
                        pl.col("target").alias("node"),
                        pl.col("source_id").alias("adjacent_id"),
                        pl.col("weight"),
                    ]
                ),
                pl.struct(
                    [
                        pl.col("target").alias("node"),
                        pl.col("target_id").alias("adjacent_id"),
                        pl.col("weight"),
                    ]
                ),
            ]
        ).alias("hit")
    ).explode("hit")
    hits = hits.unnest("hit")

    pair_rows = list(required_pairs)
    required = pl.DataFrame(
        {
            "node": [pair[0] for pair in pair_rows],
            "adjacent_id": [pair[1] for pair in pair_rows],
        }
    ).lazy()
    profile = (
        hits.join(required, on=["node", "adjacent_id"], how="inner")
        .group_by(["node", "adjacent_id"])
        .agg(pl.col("weight").max())
        .collect(streaming=True)
    )

    print(f"  aggregated {profile.height} required partner scores")
    return {
        (node, adjacent_id): weight
        for node, adjacent_id, weight in profile.iter_rows()
    }


def build_point_weight_profile(spr_path, jobs):
    """Collect direct gene-neighbour SPR weights for matrix bottom rows."""
    print("[4/5] Collecting direct edge weights ...")
    edge_pairs = {
        tuple(sorted((job["gene"], neighbour)))
        for job in jobs
        for neighbour in job["neighbours"]
    }
    if not edge_pairs:
        return {}

    relevant_names = {name for pair in edge_pairs for name in pair}
    spr = pl.scan_csv(
        spr_path,
        separator="\t",
        has_header=False,
        new_columns=["source_raw", "target_raw", "corr", "pval"],
    ).with_columns(
        [
            pl.col("source_raw")
            .str.split("_")
            .list.slice(0, 3)
            .list.join("_")
            .alias("source"),
            pl.col("target_raw")
            .str.split("_")
            .list.slice(0, 3)
            .list.join("_")
            .alias("target"),
            pl.col("corr").abs().alias("weight"),
        ]
    )
    incident = spr.filter(
        pl.col("source").is_in(relevant_names)
        | pl.col("target").is_in(relevant_names)
    ).select(
        [
            pl.min_horizontal("source", "target").alias("left"),
            pl.max_horizontal("source", "target").alias("right"),
            "weight",
        ]
    )

    pair_rows = list(edge_pairs)
    required = pl.DataFrame(
        {
            "left": [pair[0] for pair in pair_rows],
            "right": [pair[1] for pair in pair_rows],
        }
    ).lazy()
    point_profile = (
        incident.join(required, on=["left", "right"], how="inner")
        .group_by(["left", "right"])
        .agg(pl.col("weight").max())
        .collect(streaming=True)
    )

    print(f"  collected {point_profile.height} direct edge weights")
    return {
        (left, right): weight
        for left, right, weight in point_profile.iter_rows()
    }


def load_kd_table(path):
    """Load a knockdown table and remove duplicate gene IDs."""
    kd_df = pd.read_csv(path)
    if "gene_id" not in kd_df.columns:
        raise ValueError(f"{path} must contain a 'gene_id' column")
    kd_df = kd_df.set_index("gene_id")
    kd_df = kd_df[~kd_df.index.duplicated(keep="first")]
    print(f"  knockdown table: {kd_df.shape[0]} genes")
    return kd_df


def identify_co_promoters(
    jobs,
    profile,
    point_profile,
    id_to_symbol,
    name_to_id,
    var_names,
    kd_df,
    min_shared_partners,
    kd_threshold,
):
    """Apply the original matrix-overlap and knockdown co-promoter rules."""
    selected_genes = set()
    details = {}

    for job in jobs:
        gene = job["gene"]
        neighbours = job["neighbours"]
        partners = job["partners"]
        point_weights = [
            point_profile.get(tuple(sorted((gene, neighbour))), np.nan)
            for neighbour in neighbours
        ]
        partner_weights = [
            [
                profile.get((neighbour, partner), np.nan)
                for partner in partners
            ]
            for neighbour in neighbours
        ]

        point_mean = (
            float(np.mean(point_weights)) if point_weights else np.nan
        )
        partner_means = (
            # Rows are neighbours and columns are GeneHancer partners.
            # Average each partner over all neighbours, matching the original
            # matrix rule: DataFrame(partner_weights, index=neighbours).T.
            pd.DataFrame(partner_weights).mean(axis=0)
            if partner_weights
            else pd.Series(dtype=float)
        )
        partner_mean_max = (
            float(partner_means.max()) if not partner_means.empty else np.nan
        )

        # Reading the CSV back in the original notebook removes duplicate row
        # labels and keeps the first label. Reproduce that order here.
        unique_rows = {}
        for index, (partner_id, row_mean) in enumerate(
            zip(partners, partner_means)
        ):
            symbol = id_to_symbol.get(partner_id, partner_id)
            if symbol not in unique_rows:
                unique_rows[symbol] = (
                    index,
                    partner_id,
                    row_mean,
                )

        neighbour_ids = {
            name_to_id[name.replace(";", ",")]
            for name in neighbours
            if name.replace(";", ",") in name_to_id
        }
        shared_partners = neighbour_ids.intersection(partners)
        selected = len(shared_partners) >= min_shared_partners
        selection_reason = (
            f"{len(shared_partners)} shared partners"
            if selected
            else ""
        )

        if not selected:
            for symbol, (_, partner_id, row_mean) in unique_rows.items():
                if pd.isna(row_mean) or not row_mean > point_mean:
                    continue
                if partner_id not in var_names:
                    continue
                if partner_id not in kd_df.index:
                    continue
                matching_columns = [
                    str(column)
                    for column in kd_df.columns
                    if gene in str(column)
                ]
                if not matching_columns:
                    continue
                kd_value = pd.to_numeric(
                    pd.Series([kd_df.at[partner_id, matching_columns[0]]]),
                    errors="coerce",
                ).iloc[0]
                if pd.notna(kd_value) and kd_value < kd_threshold:
                    selected = True
                    selection_reason = (
                        f"{symbol} row mean {row_mean:.4g} > "
                        f"{point_mean:.4g}; knockdown {kd_value:.4g} < "
                        f"{kd_threshold:g}"
                    )
                    break

        if selected:
            selected_genes.add(gene)
        details[gene] = {
            "point_mean": point_mean,
            "partner_mean_max": partner_mean_max,
            "n_shared_partners": len(shared_partners),
            "selected_co_promoter": selected,
            "selection_reason": selection_reason,
        }

    return selected_genes, details


def write_score_matrices(
    jobs,
    profile,
    point_profile,
    id_to_symbol,
    details,
    output_dir,
    cell,
    progress=True,
):
    """Write transposed score matrices and a per-gene summary table."""
    print("[5/5] Writing score matrices and co-promoter calls ...")
    records = []

    for job in tqdm(
        jobs,
        desc="  Write score matrices",
        disable=not progress,
    ):
        gene = job["gene"]
        neighbours = job["neighbours"]
        partners = job["partners"]
        point_weights = [
            point_profile.get(tuple(sorted((gene, neighbour))), np.nan)
            for neighbour in neighbours
        ]
        partner_weights = [
            [
                profile.get((neighbour, partner), np.nan)
                for partner in partners
            ]
            for neighbour in neighbours
        ]
        matrix = pd.DataFrame(
            partner_weights,
            index=neighbours,
            columns=[
                id_to_symbol.get(partner, partner) for partner in partners
            ],
        )
        matrix[gene] = point_weights

        matrix_path = Path(output_dir) / f"{gene}.csv"
        matrix.T.to_csv(matrix_path)
        gene_details = details[gene]
        records.append(
            {
                "gene": gene,
                "ensembl_id": job["ensembl_id"],
                "n_neighbours": len(neighbours),
                "n_ghancer_partners": len(partners),
                "point_mean": gene_details["point_mean"],
                "partner_mean_max": gene_details["partner_mean_max"],
                "n_shared_partners": gene_details["n_shared_partners"],
                "selected_co_promoter": gene_details[
                    "selected_co_promoter"
                ],
                "selection_reason": gene_details["selection_reason"],
                "matrix": str(matrix_path),
            }
        )

    summary_path = Path(output_dir) / (
        f"{cell}_genehancer_spr_summary.tsv"
    )
    pd.DataFrame.from_records(records).to_csv(
        summary_path,
        sep="\t",
        index=False,
    )
    print(f"  summary -> {summary_path}")


def write_co_promoters(selected_genes, output_dir, cell):
    """Write the sorted co-promoter gene list."""
    output_path = Path(output_dir) / f"{cell}_co_promoter_genes.txt"
    pd.Series(sorted(selected_genes), dtype="object").to_csv(
        output_path,
        index=False,
        header=False,
    )
    print(
        f"  selected {len(selected_genes)} co-promoter genes -> "
        f"{output_path}"
    )


def write_filtered_clusters(
    cluster_path,
    selected_genes,
    output_dir,
    cell,
    min_cluster_size,
):
    """Remove co-promoters while preserving the order of retained genes."""
    retained_clusters = []
    removed_clusters = 0
    with open(cluster_path, encoding="utf-8") as handle:
        for line in handle:
            genes = [gene for gene in line.rstrip("\n").split("\t") if gene]
            retained = [
                gene for gene in genes if gene not in selected_genes
            ]
            if len(retained) < min_cluster_size:
                removed_clusters += 1
                continue
            retained_clusters.append(retained)

    output_path = Path(output_dir) / f"{cell}_rmco_cluster.txt"
    with open(output_path, "w", encoding="utf-8") as handle:
        for genes in retained_clusters:
            handle.write("\t".join(genes) + "\n")
    print(
        f"  retained {len(retained_clusters)} clusters and removed "
        f"{removed_clusters} clusters smaller than {min_cluster_size} -> "
        f"{output_path}"
    )


def main():
    args = parse_args()
    if args.top_n <= 0:
        raise ValueError("--top-n must be positive")
    if args.min_shared_partners <= 0:
        raise ValueError("--min-shared-partners must be positive")
    if args.min_cluster_size <= 0:
        raise ValueError("--min-cluster-size must be positive")

    output_dir = Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress = not args.no_progress

    print(f"Cell line: {args.cell}")
    overlap, id_to_symbol = build_genehancer_overlap(
        args.genehancer_gff,
        args.gene_mapping,
        args.feature_name,
        args.feature_match,
        progress=progress,
    )
    name_to_id, var_names = load_bulk_metadata(
        args.bulk_h5ad,
        args.name_key_parts,
        args.obs_column,
    )
    graph = load_filter_graph(args.filter_edges)
    jobs, top_names, required_pairs = collect_gene_jobs(
        graph,
        name_to_id,
        overlap,
        args.top_n,
        progress=progress,
    )
    profile = build_spr_profile(
        args.spr_edges,
        name_to_id,
        top_names,
        required_pairs,
    )
    point_profile = build_point_weight_profile(args.spr_edges, jobs)
    kd_df = load_kd_table(args.kd_csv)
    selected_genes, details = identify_co_promoters(
        jobs,
        profile,
        point_profile,
        id_to_symbol,
        name_to_id,
        var_names,
        kd_df,
        args.min_shared_partners,
        args.kd_threshold,
    )
    write_score_matrices(
        jobs,
        profile,
        point_profile,
        id_to_symbol,
        details,
        output_dir,
        args.cell,
        progress=progress,
    )
    write_co_promoters(selected_genes, output_dir, args.cell)
    write_filtered_clusters(
        args.cluster_file,
        selected_genes,
        output_dir,
        args.cell,
        args.min_cluster_size,
    )
    print("Done.")


if __name__ == "__main__":
    main()
