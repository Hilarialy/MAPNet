#!/usr/bin/env python3
"""
Parameterized script: correlation-based gene network clustering pipeline.

Encapsulates the workflow from new_cluster.ipynb:
    1. Load h5ad bulk data
    2. Select highly variable genes (HVGs) by clean_mean and clean_std thresholds
    3. Filter perturbation samples by pct_expr (and optionally by cell count)
    4. Build expression matrix
    5. Compute pairwise Pearson/Spearman correlations (multiprocessing)
    6. Apply FDR correction and filter edges
    7. Build network, keep top-N edges per node
    8. Run ClusterONE and sort results

Examples:
    # RPE1 with Pearson correlation
    python run_cluster.py \\
        --input_h5ad /mydir/data/rpe1_normalized_bulk_01.h5ad \\
        --output_dir /mydir/network/ \\
        --prefix rpe1 \\
        --correlation spearman

    # K562 with Spearman correlation
    python run_cluster.py \\
        --input_h5ad /mydir/data/K562_gwps_normalized_bulk_01.h5ad \\
        --output_dir /mydir/network/ \\
        --prefix k562 \\
        --correlation spearman
        --min_cells 10


    # Custom thresholds
    python run_cluster.py \\
        --input_h5ad /path/to/input.h5ad \\
        --output_dir /path/to/output \\
        --prefix my_experiment \\
        --correlation spearman \\
        --n_cpus 20 \\
        --clean_mean_threshold 0.5 \\
        --clean_std_percentile 80 \\
        --cor_threshold 0.5 \\
        --fdr_threshold 1e-10 \\
        --top_n_edges 10
"""

import argparse
import gc
import os
from multiprocessing import Pool

import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import scanpy as sc
import scipy.stats as stats
import tqdm
from natsort import natsorted
from statsmodels.stats.multitest import multipletests


def parse_args():
    parser = argparse.ArgumentParser(
        description="Correlation-based gene network clustering pipeline"
    )
    # Required
    parser.add_argument(
        "--input_h5ad", required=True,
        help="Path to input .h5ad file (bulk normalized data)"
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Output directory for all result files"
    )
    parser.add_argument(
        "--prefix", required=True,
        help="Prefix for output filenames (e.g. 'rpe1', 'k562')"
    )

    # Correlation method
    parser.add_argument(
        "--correlation", choices=["pearson", "spearman"], default="pearson",
        help="Correlation method (default: pearson)"
    )

    # Thresholds
    parser.add_argument(
        "--clean_mean_threshold", type=float, default=0.25,
        help="Minimum clean_mean for HVG selection (default: 0.25)"
    )
    parser.add_argument(
        "--clean_std_percentile", type=float, default=70,
        help="Percentile threshold for clean_std in HVG selection (default: 70)"
    )
    parser.add_argument(
        "--pct_expr_threshold", type=float, default=-0.3,
        help="Samples with pct_expr below this value are retained (default: -0.3)"
    )
    parser.add_argument(
        "--cell_count_column", type=str, default=None,
        help="Column name in bulk.obs for per-perturbation cell count. "
             "If set, perturbations with fewer than --min_cells are filtered out."
    )
    parser.add_argument(
        "--min_cells", type=int, default=10,
        help="Minimum number of cells per perturbation to retain (default: 10). "
             "Only used when --cell_count_column is set."
    )
    parser.add_argument(
        "--cor_threshold", type=float, default=0.3,
        help="Absolute correlation threshold for edge filtering (default: 0.3)"
    )
    parser.add_argument(
        "--fdr_threshold", type=float, default=1e-20,
        help="FDR threshold for edge filtering (default: 1e-20)"
    )
    parser.add_argument(
        "--top_n_edges", type=int, default=5,
        help="Number of top edges to keep per node (default: 5)"
    )

    # Compute
    parser.add_argument(
        "--n_cpus", type=int, default=10,
        help="Number of CPUs for multiprocessing (default: 10)"
    )

    # External tools
    parser.add_argument(
        "--cluster_one_jar",
        default="/DataM/lyh/software/cluster_one-1.0.jar",
        help="Path to cluster_one-1.0.jar"
    )

    return parser.parse_args()


def select_hvgs(bulk, clean_mean_threshold, clean_std_percentile):
    """Select highly variable genes based on clean_mean and clean_std."""
    per30 = np.percentile(bulk.var["clean_std"], clean_std_percentile)
    hvgs = bulk.var[
        (bulk.var["clean_mean"] > clean_mean_threshold) & (bulk.var["clean_std"] > per30)
    ].index.tolist()
    return hvgs


def filter_samples(bulk, pct_expr_threshold, cell_count_column=None, min_cells=10):
    """Filter samples by pct_expr and optionally by per-perturbation cell count."""
    mask = bulk.obs["pct_expr"] < pct_expr_threshold
    if cell_count_column is not None:
        if cell_count_column not in bulk.obs.columns:
            raise ValueError(
                f"Cell count column '{cell_count_column}' not found in bulk.obs. "
                f"Available columns: {list(bulk.obs.columns)}"
            )
        mask = mask & (bulk.obs[cell_count_column] >= min_cells)
    sample_ids = bulk.obs[mask].index.tolist()
    return sample_ids


def calculate_correlation(sg, expr_df, i, out_path, method="pearson"):
    """Calculate pairwise correlations for row i against all rows j > i, write edges to file."""
    corr_func = stats.pearsonr if method == "pearson" else stats.spearmanr
    with open(out_path, "a") as out:
        p_edges = []
        for j in range(i + 1, expr_df.shape[0]):
            p_cor = corr_func(expr_df.iloc[i, :], expr_df.iloc[j, :])
            p_edges.append([sg[i], sg[j], str(p_cor.statistic), str(p_cor.pvalue)])
        for e in p_edges:
            out.write("\t".join(e) + "\n")
    del expr_df, sg
    gc.collect()


def compute_pairwise_correlations(
    sg, expr_df, edges_path, method="pearson", n_cpus=10
):
    """Compute all pairwise correlations using multiprocessing."""
    # Clear / create edges file
    with open(edges_path, "w") as _:
        pass

    pool = Pool(n_cpus)
    for i in range(expr_df.shape[0]):
        pool.apply_async(calculate_correlation, (sg, expr_df, i, edges_path, method))
        gc.collect()
    pool.close()
    pool.join()
    print(f"Pairwise correlations written to: {edges_path}")


def filter_and_build_network(
    edges_path, cor_threshold, fdr_threshold, top_n, prefix, output_dir
):
    """Load edges, apply FDR correction, filter, build network, keep top-N edges."""
    # Load edges (polars)
    edges_df = pl.read_csv(
        edges_path, separator="\t", has_header=False,
        new_columns=["source_raw", "target_raw", "corr", "pval"],
    )

    # Apply FDR correction on p-values
    fdr_values = multipletests(edges_df["pval"].to_numpy(), method="fdr_BH")[1]
    edges_df = edges_df.with_columns(pl.Series("fdr", fdr_values))

    # Filter by correlation and FDR
    filter_edges = edges_df.filter(
        pl.col("corr").abs() > cor_threshold
    ).filter(
        pl.col("fdr") < fdr_threshold
    )

    # Rename nodes: keep only gene name parts ('_'.join(split('_')[1:3]))
    filter_edges = filter_edges.with_columns([
        pl.col("source_raw").str.split("_").list.slice(0, 3).list.join("_").alias("source"),
        pl.col("target_raw").str.split("_").list.slice(0, 3).list.join("_").alias("target"),
    ])

    # Add absolute correlation column
    filter_edges = filter_edges.with_columns(
        pl.col("corr").abs().alias("weight")
    )

    # Save filtered edges
    filter_path = os.path.join(output_dir, f"{prefix}_filter.edges")
    filter_edges.select(["source", "target", "corr", "pval", "fdr", "weight"]).write_csv(
        filter_path, separator="\t", include_header=False
    )
    n_filtered = filter_edges.height
    print(f"Filtered edges saved to: {filter_path}")
    print(f"  Number of filtered edges: {n_filtered}")

    # Build graph
    edge_tuples = list(
        filter_edges.select(["source", "target", "weight"]).iter_rows()
    )
    filter_g = nx.Graph()
    filter_g.add_weighted_edges_from(edge_tuples)
    print(f"  Graph built with {len(filter_g.nodes())} nodes and {len(filter_g.edges())} edges")

    # Keep top-N edges per node
    top_edges = []
    for g in tqdm.tqdm(list(filter_g.nodes()), desc="Selecting top edges"):
        edges = sorted(
            filter_g.edges(g, data="weight"), key=lambda e: e[-1], reverse=True
        )[:top_n]
        top_edges.extend(edges)

    top_df = pl.DataFrame(
        {"source": [e[0] for e in top_edges],
         "target": [e[1] for e in top_edges],
         "weight": [e[2] for e in top_edges]},
    ).with_columns([
        pl.col("source").str.replace_all(",", ";"),
        pl.col("target").str.replace_all(",", ";"),
    ])

    top_path = os.path.join(output_dir, f"{prefix}_top{top_n}.edges")
    top_df.write_csv(top_path, separator="\t", include_header=False)
    print(f"Top-{top_n} edges saved to: {top_path}")

    return top_path, filter_g


def run_cluster_one(top_edges_path, output_dir, prefix, top_n, cluster_one_jar):
    """Run ClusterONE Java tool and sort the output."""
    cluster_raw = os.path.join(output_dir, f"{prefix}_top{top_n}.cluster")
    cluster_sort = os.path.join(output_dir, f"{prefix}_top{top_n}.sort.cluster")

    cmd = f"java -jar {cluster_one_jar} {top_edges_path} > {cluster_raw}"
    print(f"Running ClusterONE: {cmd}")
    ret = os.system(cmd)
    if ret != 0:
        print(f"Warning: ClusterONE exited with code {ret}")

    # Sort cluster output
    sort_cluster_one(cluster_raw, cluster_sort)
    print(f"Sorted clusters saved to: {cluster_sort}")
    return cluster_sort


def sort_cluster_one(input_f, output_f):
    """Sort ClusterONE output: natsort within each line, then natsort all lines."""
    sort_c = []
    with open(input_f, "r") as f:
        for line in f:
            sort_c.append("\t".join(natsorted(line.strip().split("\t"))))
    sort_c = natsorted(sort_c)

    with open(output_f, "w") as out:
        for i in sort_c:
            out.write(i + "\n")


def main():
    args = parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load data
    print(f"Loading data from: {args.input_h5ad}")
    bulk = sc.read(args.input_h5ad)
    print(f"  Loaded: {bulk.shape[0]} cells x {bulk.shape[1]} genes")

    # 2. Select HVGs
    hvgs = select_hvgs(bulk, args.clean_mean_threshold, args.clean_std_percentile)
    print(f"HVGs selected: {len(hvgs)}")

    # Save HVG list
    hvg_path = os.path.join(args.output_dir, f"{args.prefix}_hvg.txt")
    pd.Series(hvgs).to_csv(hvg_path, index=False, header=False)
    print(f"HVG list saved to: {hvg_path}")

    # 3. Filter samples
    sg_kd03 = filter_samples(
        bulk, args.pct_expr_threshold,
        cell_count_column=args.cell_count_column,
        min_cells=args.min_cells,
    )
    if args.cell_count_column:
        print(
            f"Samples retained (pct_expr < {args.pct_expr_threshold} "
            f"& {args.cell_count_column} >= {args.min_cells}): {len(sg_kd03)}"
        )
    else:
        print(f"Samples retained (pct_expr < {args.pct_expr_threshold}): {len(sg_kd03)}")

    # 4. Build expression matrix
    expr_df = pd.DataFrame(bulk[sg_kd03, hvgs].X, columns=hvgs, index=sg_kd03)
    print(f"Expression matrix: {expr_df.shape[0]} samples x {expr_df.shape[1]} genes")

    # 5. Compute pairwise correlations
    corr_short = "pcor" if args.correlation == "pearson" else "spr"
    edges_path = os.path.join(args.output_dir, f"{args.prefix}_{corr_short}.edges")
    print(f"Computing {args.correlation} correlations ({args.n_cpus} CPUs)...")
    compute_pairwise_correlations(
        sg_kd03, expr_df, edges_path, method=args.correlation, n_cpus=args.n_cpus
    )
    del expr_df
    gc.collect()

    # 6-7. Filter edges, build network, select top-N edges
    top_edges_path, filter_g = filter_and_build_network(
        edges_path,
        args.cor_threshold,
        args.fdr_threshold,
        args.top_n_edges,
        args.prefix,
        args.output_dir,
    )

    # 8. Run ClusterONE
    cluster_sort_path = run_cluster_one(
        top_edges_path, args.output_dir, args.prefix, args.top_n_edges, args.cluster_one_jar
    )

    print("\n=== Pipeline complete ===")
    print(f"Output files in: {args.output_dir}")
    print(f"  HVGs:              {hvg_path}")
    print(f"  Raw edges:         {edges_path}")
    print(f"  Filtered edges:    {os.path.join(args.output_dir, f'{args.prefix}_filter.edges')}")
    print(f"  Top-{args.top_n_edges} edges:      {top_edges_path}")
    print(f"  Clusters (sorted): {cluster_sort_path}")


if __name__ == "__main__":
    main()
