#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
== OUTDATED DESCRIOPTION ==

TODO: update to include the new clustering methods and new distance matrix
estimation

assign molecular similarity clusters with the Butina algorithm ran on Tanimoto
distances of the given molecular fingerprint type, and with the given cutoff

the output is a parquet file with the same columns as the input, but with
an additional column 'CLUSTER_ID' that contains the cluster id for each
molecule
*/
process assign_clusters {

    memory '64 GB'
    cpus "${params.num_workers}"

    publishDir "${out_dir}",
                pattern: 'dataset/*.pq',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/train_clustered.pq'

    script:
    """
    mkdir -p dataset

    export OMP_NUM_THREADS=${params.num_workers}

    assign_clusters.py \
        input/parquet_file.pq \
        ${params.mol_fp_for_distance} \
        ${params.butina_cutoff} \
        ${params.train_data_clustering_method} \
        ${params.k_means_n_clusters} \
        dataset/train_clustered.pq \
    """

}


/*
vizualize the clusters assigned by assign_clusters(), plotting maximum n points
per cluster on a reduced 2D space based on differqent molecular fingerprint
types
*/
process viz_clusters {

    memory '64 GB'
    cpus "${params.num_workers}"

    publishDir "${out_dir}",
                pattern: 'dataset/*.pdf',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/train_clustered_*.pdf'

    script:
    """
    mkdir -p dataset

    export OMP_NUM_THREADS=${params.num_workers}

    viz_clusters.py \
        input/parquet_file.pq \
        ${params.viz_cluster_max_n_points} \
        dataset/train_clustered_
    """

}