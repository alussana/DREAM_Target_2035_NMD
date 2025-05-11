#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
assign molecular similarity clusters with the Butina algorithm ran on Tanimoto
distances of the given molecular fingerprint type, and with the given cutoff

the output is a parquet file with the same columns as the input, but with
an additional column 'CLUSTER_ID' that contains the cluster id for each
molecule
*/
process assign_clusters {

    memory '64 GB'

    publishDir "${out_dir}",
                pattern: 'dataset/*.pt',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/*.pt'

    script:
    """
    mkdir -p dataset/

    assign_clusters.py \
        input/parquet_file.pq \
        ${params.mol_fp_for_distance} \
        ${params.butina_cutoff} \
        dataset/train_clustered.pq \
    """

}