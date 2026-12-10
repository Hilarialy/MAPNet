# -*- coding: utf-8 -*-
"""
module_core_peripheral_role.py

Assign core and peripheral roles to genes within each module (cluster).
Method: Top-K strong edges followed by GMM selection using BIC.

Usage:
    python module_core_peripheral_role.py \
        --cluster-file rpe1_rmco_cluster.txt \
        --edges-file rpe1_spr.edges \
        --out rpe1_roles.csv
"""

import argparse
import warnings

import numpy as np
import pandas as pd
import polars as pl
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

warnings.filterwarnings('ignore')


# ============================================================
# 1. Input data loading
# ============================================================
def load_data(cluster_file):
    """Load a tab-separated *_rmco_cluster.txt file."""
    cluster_rows = []
    with open(cluster_file, encoding='utf-8') as f:
        for cluster_idx, line in enumerate(f):
            genes = [
                gene.strip()
                for gene in line.rstrip('\n').split('\t')
                if gene.strip()
            ]
            if genes:
                cluster_rows.append({
                    'cluster': cluster_idx,
                    'target': ','.join(genes)
                })

    return pd.DataFrame(cluster_rows, columns=['cluster', 'target'])


# ============================================================
# 2. Load the edge file with polars and build the perturbation network
# ------------------------------------------------------------
# The returned polars DataFrame contains subject, object, cor, pvalue, and
# weight. weight = |cor|. subject/object use the first three target-name
# components to produce stable target identifiers.
# ============================================================
def build_perturb_df(edges_file):
    """Load a <cell>_spr.edges file and normalize its subjects and objects."""
    # Load the edge file
    perturb_df = pl.read_csv(
        edges_file,
        separator='\t',
        has_header=False,
        new_columns=['col0', 'col1', 'cor', 'pvalue']
    )

    # Filter out names containing "non-"
    perturb_df = perturb_df.filter(
        ~pl.col('col0').str.contains('non-') &
        ~pl.col('col1').str.contains('non-')
    )

    # Keep the first three underscore-separated components as target IDs
    perturb_df = perturb_df.with_columns([
        pl.col('col0').str.split('_').list.slice(0, 3).list.join('_').alias('subject'),
        pl.col('col1').str.split('_').list.slice(0, 3).list.join('_').alias('object')
    ]).select(['subject', 'object', 'cor', 'pvalue'])

    # weight = |cor|
    perturb_df = perturb_df.with_columns(
        pl.col('cor').abs().alias('weight')
    )

    return perturb_df


# ============================================================
# 3. Identify core and peripheral components with Top-K, GMM, and BIC
# ============================================================
def identify_core_peripheral_components_gmm(
    cluster_df: pd.DataFrame,
    perturb_df: pl.DataFrame,
    top_k_percentile: float = 40,
    min_core_connections: int = 3,
    min_strong_edges: int = 5,
    max_gmm_components: int = 3,
):
    """
    Identify core and peripheral components using Top-K strong edges,
    GMM, and BIC.

    Workflow
    --------
    1. Extract internal network edges for each cluster.
    2. Sort by abs(weight) and retain the strongest Top-K% edges.
    3. Compute weighted_degree_strong for each gene as the sum of
       abs(weight) over its incident Top-K strong edges.
    4. Fit one-dimensional GMMs with n_components = 1..max and select the
       component count using BIC.
    5. If the best GMM has at least two components, the component with the
       highest mean is core and all others are peripheral. If the best GMM
       has one component, apply the conservative fallback classification.
    6. Use min_core_connections as a minimum strong-edge count so that a
       node with only a few incidental strong edges is not called core.

    Parameters
    ----------
    cluster_df : pd.DataFrame
        Cluster annotations with cluster and comma-separated target columns.
    perturb_df : pl.DataFrame
        Network edges with subject, object, and weight columns.
    top_k_percentile : float
        Fraction of highest-weight edges retained as strong edges. For
        example, 40 retains the strongest 40%.
    min_core_connections : int
        Minimum number of strong connections required for a core gene. This
        is a connection-count guard rather than a weighted-degree threshold.
    min_strong_edges : int
        Minimum number of strongest edges retained per cluster.
    max_gmm_components : int
        Maximum number of GMM components. Two or three is recommended.

    Returns
    -------
    result_df : pd.DataFrame
        Core/peripheral role and supporting metrics for each gene.
    """

    all_results = []

    # --------------------------------------------------------
    # Step 1: Parse gene lists from cluster_df
    # --------------------------------------------------------
    print("Step 1: Parsing gene lists from cluster_df...")

    cluster_gene_lists = {}
    for idx, row in cluster_df.iterrows():
        genes = [
            g.strip().replace(';', ',')
            for g in str(row['target']).split(',')
            if g.strip()
        ]
        cluster_gene_lists[row['cluster']] = {
            'genes': genes,
            'n_genes': len(genes)
        }

    print(f"  Clusters: {len(cluster_gene_lists)}")
    print(f"  Total gene entries: {sum(len(v['genes']) for v in cluster_gene_lists.values())}")

    # --------------------------------------------------------
    # Step 2: Collect the union of all cluster genes
    # --------------------------------------------------------
    print("\nStep 2: Collecting all cluster genes...")

    all_cluster_genes = set()
    for info in cluster_gene_lists.values():
        all_cluster_genes.update(info['genes'])

    print(f"  Unique genes: {len(all_cluster_genes)}")

    # --------------------------------------------------------
    # Step 3: Filter relevant edges from perturb_df
    # --------------------------------------------------------
    print("\nStep 3: Filtering cluster-internal edges from perturb_df...")
    print(f"  perturb_df rows: {perturb_df.shape[0]:,}")

    all_cluster_genes_list = list(all_cluster_genes)

    batch_size = 500
    gene_batches = [
        all_cluster_genes_list[i:i + batch_size]
        for i in range(0, len(all_cluster_genes_list), batch_size)
    ]

    filtered_parts = []
    print(f"  Filtering in {len(gene_batches)} batches...")

    for batch in tqdm(gene_batches, desc="  Filtering gene batches"):
        batch_set = set(batch)
        part = perturb_df.filter(
            pl.col("subject").is_in(batch_set) &
            pl.col("object").is_in(all_cluster_genes)
        )
        if part.shape[0] > 0:
            filtered_parts.append(part)

    if filtered_parts:
        intra_edges = pl.concat(filtered_parts)
    else:
        print("  Warning: no cluster-internal edges were found!")
        return pd.DataFrame()

    print(f"  Edges after filtering: {intra_edges.shape[0]:,}")

    # --------------------------------------------------------
    # Step 4: Assign core/peripheral roles cluster by cluster
    # --------------------------------------------------------
    print("\nStep 4: Assigning core/peripheral roles (Top-K + GMM + BIC)...")

    for cluster_idx, info in tqdm(
        cluster_gene_lists.items(),
        desc="  Processing clusters",
        total=len(cluster_gene_lists)
    ):
        genes = info['genes']
        gene_set = set(genes)
        n_genes = info['n_genes']

        # ----------------------------------------------------
        # Special case: empty cluster
        # ----------------------------------------------------
        if n_genes == 0:
            continue

        # ----------------------------------------------------
        # Special case: single-gene cluster
        # ----------------------------------------------------
        if n_genes == 1:
            all_results.append({
                'cluster': cluster_idx,
                'gene': genes[0],
                'role': 'core',
                'weighted_degree': 0.0,
                'weighted_degree_strong': 0.0,
                'n_strong_connections': 0,
                'n_total_connections': 0,
                'mean_weight': 0.0,
                'max_weight': 0.0,
            })
            continue

        # ----------------------------------------------------
        # Extract edges internal to this cluster
        # ----------------------------------------------------
        cluster_edges = intra_edges.filter(
            pl.col("subject").is_in(gene_set) &
            pl.col("object").is_in(gene_set)
        )

        # ----------------------------------------------------
        # No internal edges: classify every gene as peripheral
        # ----------------------------------------------------
        if cluster_edges.shape[0] == 0:
            for gene in genes:
                all_results.append({
                    'cluster': cluster_idx,
                    'gene': gene,
                    'role': 'peripheral',
                    'weighted_degree': 0.0,
                    'weighted_degree_strong': 0.0,
                    'n_strong_connections': 0,
                    'n_total_connections': 0,
                    'mean_weight': 0.0,
                    'max_weight': 0.0,
                })
            continue

        # ----------------------------------------------------
        # Convert to pandas
        # ----------------------------------------------------
        edges_pd = cluster_edges.to_pandas()
        edges_pd['weight'] = pd.to_numeric(edges_pd['weight'], errors='coerce')
        edges_pd = edges_pd.dropna(subset=['weight'])

        if edges_pd.empty:
            for gene in genes:
                all_results.append({
                    'cluster': cluster_idx,
                    'gene': gene,
                    'role': 'peripheral',
                    'weighted_degree': 0.0,
                    'weighted_degree_strong': 0.0,
                    'n_strong_connections': 0,
                    'n_total_connections': 0,
                    'mean_weight': 0.0,
                    'max_weight': 0.0,
                })
            continue

        n_edges = len(edges_pd)

        # ----------------------------------------------------
        # Select the Top-K strong edges
        # ----------------------------------------------------
        edges_pd['abs_weight'] = edges_pd['weight'].abs()

        # Retain at least min_strong_edges edges
        k = max(int(n_edges * top_k_percentile / 100), min_strong_edges)
        k = min(k, n_edges)

        strong_edges = edges_pd.nlargest(k, 'abs_weight')

        # ----------------------------------------------------
        # Compute network metrics for each gene
        # ----------------------------------------------------
        gene_stats = {}

        for gene in genes:
            gene_edges_all = edges_pd[
                (edges_pd['subject'] == gene) |
                (edges_pd['object'] == gene)
            ]
            gene_edges_strong = strong_edges[
                (strong_edges['subject'] == gene) |
                (strong_edges['object'] == gene)
            ]

            if gene_edges_all.empty:
                gene_stats[gene] = {
                    'weighted_degree': 0.0,
                    'weighted_degree_strong': 0.0,
                    'n_strong_connections': 0,
                    'n_total_connections': 0,
                    'mean_weight': 0.0,
                    'max_weight': 0.0
                }
                continue

            weights_all = gene_edges_all['abs_weight'].values
            weights_strong = (
                gene_edges_strong['abs_weight'].values
                if not gene_edges_strong.empty
                else np.array([])
            )

            gene_stats[gene] = {
                'weighted_degree': weights_all.sum(),
                'weighted_degree_strong': weights_strong.sum(),
                'n_strong_connections': len(gene_edges_strong),
                'n_total_connections': len(gene_edges_all),
                'mean_weight': weights_all.mean(),
                'max_weight': weights_all.max()
            }

        # ----------------------------------------------------
        # GMM + BIC
        # ----------------------------------------------------
        weighted_degrees_strong = np.array(
            [gene_stats[g]['weighted_degree_strong'] for g in genes],
            dtype=float
        )

        # Handle all-zero weighted degrees or zero variance
        if (len(weighted_degrees_strong) == 0 or
                np.all(weighted_degrees_strong <= 0) or
                np.std(weighted_degrees_strong) == 0):

            gmm_labels = np.zeros(len(genes), dtype=int)
            gmm_probabilities = np.ones(len(genes), dtype=float)
            best_n_components = 1
            bic_dict = {1: np.nan, 2: np.nan, 3: np.nan}
            component_means = {0: np.mean(weighted_degrees_strong)}

        else:
            # GMMs are scale-sensitive; log1p limits extreme values
            X = np.log1p(weighted_degrees_strong).reshape(-1, 1)

            # The component count cannot exceed the number of genes
            max_components = min(max_gmm_components, len(genes))

            bic_dict = {}
            gmm_models = {}

            for n_components in range(1, max_components + 1):
                try:
                    gmm = GaussianMixture(
                        n_components=n_components,
                        covariance_type='full',
                        random_state=42,
                        n_init=10,
                        reg_covar=1e-6
                    )
                    gmm.fit(X)
                    bic_dict[n_components] = gmm.bic(X)
                    gmm_models[n_components] = gmm
                except Exception:
                    bic_dict[n_components] = np.inf

            # Select the best model using BIC
            best_n_components = min(bic_dict, key=bic_dict.get)
            best_gmm = gmm_models[best_n_components]

            posterior = best_gmm.predict_proba(X)
            gmm_labels = best_gmm.predict(X)
            gmm_probabilities = posterior[
                np.arange(len(genes)), gmm_labels
            ]

            # Component means in log space
            component_means = {
                i: best_gmm.means_[i, 0]
                for i in range(best_n_components)
            }

        # ----------------------------------------------------
        # Determine the core component
        # ----------------------------------------------------
        if best_n_components == 1:
            # Single component: no clear two-component structure;
            # use min_core_connections as the conservative fallback
            core_component = 0
        else:
            # Multiple components: the highest log-space mean is core
            core_component = max(component_means, key=component_means.get)

        # ----------------------------------------------------
        # Build the role output for each gene
        # ----------------------------------------------------
        max_degree = (
            weighted_degrees_strong.max()
            if weighted_degrees_strong.max() > 0
            else 1.0
        )

        for i, gene in enumerate(genes):
            stats = gene_stats[gene]
            component = int(gmm_labels[i])
            probability = float(gmm_probabilities[i])

            # Core requires the core component and enough strong connections
            is_core = (
                component == core_component and
                stats['n_strong_connections'] >= min_core_connections and
                stats['weighted_degree'] > 0
            )

            # Core score: continuous relative strength without a threshold
            core_score = stats['weighted_degree_strong'] / max_degree

            all_results.append({
                'cluster': cluster_idx,
                'gene': gene,
                'role': 'core' if is_core else 'peripheral',
                'weighted_degree': round(stats['weighted_degree'], 6),
                'weighted_degree_strong': round(stats['weighted_degree_strong'], 6),
                'n_strong_connections': stats['n_strong_connections'],
                'n_total_connections': stats['n_total_connections'],
                'mean_weight': round(stats['mean_weight'], 6),
                'max_weight': round(stats['max_weight'], 6),
            })

    # --------------------------------------------------------
    # Step 5: Finalize results
    # --------------------------------------------------------
    result_df = pd.DataFrame(all_results)

    if len(result_df) > 0:
        core_n = (result_df['role'] == 'core').sum()
        print(f"\nDone: {len(result_df)} gene entries, "
              f"{core_n} core and {len(result_df) - core_n} peripheral")

    # Export only the role call, identifiers, and strong-edge weight sum
    result_df = result_df.rename(columns={
        'cluster': 'module_id',
        'gene': 'target_name',
        'weighted_degree_strong': 'strong_weight_sum',
    })[['module_id', 'target_name', 'role', 'strong_weight_sum']]

    return result_df


# ============================================================
# 4. Main workflow
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Assign core/peripheral roles to genes in each module (cluster)'
    )
    parser.add_argument('--cell', default='rpe1',
                        help="Cell line label, such as rpe1 or k562_gwps (default: rpe1)")
    parser.add_argument('--cluster-file', required=True,
                        help="Path to the *_rmco_cluster.txt file")
    parser.add_argument('--edges-file', required=True,
                        help="Path to the network edge file")
    parser.add_argument('--top-k', type=float, default=40,
                        help="Percentage of strongest internal edges to retain (default: 40)")
    parser.add_argument('--min-core-connections', type=int, default=3,
                        help="Minimum strong connections required for a core call (default: 3)")
    parser.add_argument('--min-edges', type=int, default=5,
                        help="Minimum number of strongest edges retained per cluster (default: 5)")
    parser.add_argument('--out', default=None,
                        help="Output CSV path (default: <cell>_module_core_peripheral_roles.csv)")
    args = parser.parse_args()

    # 1) Load cluster annotations
    cluster_df = load_data(args.cluster_file)

    # 2) Load the edge file and build the perturbation network
    perturb_df = build_perturb_df(args.edges_file)

    # 3) Assign core/peripheral roles
    result_df = identify_core_peripheral_components_gmm(
        cluster_df=cluster_df,
        perturb_df=perturb_df,
        top_k_percentile=args.top_k,
        min_core_connections=args.min_core_connections,
        min_strong_edges=args.min_edges,
        max_gmm_components=2,     # Restrict the model to core/peripheral groups
    )

    # 4) Save results
    out = args.out or '%s_module_core_peripheral_roles.csv' % args.cell
    result_df.to_csv(out, index=False)
    print(f"Results saved to: {out}")


if __name__ == '__main__':
    main()
