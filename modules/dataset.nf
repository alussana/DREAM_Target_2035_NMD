#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
TODO: update to include the new clustering methods and new distance matrix
estimation

== OUTDATED DESCRIPTION ==

assign molecular similarity clusters with the Butina algorithm ran on Tanimoto
distances of the given molecular fingerprint type, and with the given cutoff

the output is a parquet file with the same columns as the input, but with
an additional column 'CLUSTER_ID' that contains the cluster id for each
molecule

.META: dataset/train_clustered.pq
1     SMILES
2     COMPOUND_ID
3     LIBRARY_ID
4     BB1_ID
5     BB2_ID
6     BB3_ID
7     TARGET_ID
8     TARGET_VALUE
9     NTC_VALUE
10    ENRICHMENT
11    LABEL
12    ECFP4
13    ECFP6
14    FCFP4
15    FCFP6
16    MACCS
17    RDK
18    AVALON
19    ATOMPAIR
20    TOPTOR
21    MW
22    ALOGP
23    CLUSTER_ID
*/
process assign_clusters {

    memory '64 GB'
    cpus "${params.num_workers}"

    publishDir "${out_dir}",
                pattern: 'dataset/step_1/*.pq',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        tuple (
            path('dataset/step_1/train_clustered.pq'),
            path('dataset/step_1/train_centroids.pkl')
        )

    script:
    """
    mkdir -p dataset/step_1/

    export OMP_NUM_THREADS=${params.num_workers}

    assign_clusters.py \
        input/parquet_file.pq \
        ${params.mol_fp_for_distance} \
        ${params.butina_cutoff} \
        ${params.train_data_clustering_method} \
        ${params.k_means_n_clusters} \
        dataset/step_1/train_clustered.pq \
        dataset/step_1/train_centroids.pkl
    """

}


/*
TODO: update to include the new clustering methods and new distance matrix
estimation

== OUTDATED DESCRIPTION ==

assign molecular similarity clusters with the Butina algorithm ran on Tanimoto
distances of the given molecular fingerprint type, and with the given cutoff

the output is a parquet file with the same columns as the input, but with
an additional column 'CLUSTER_ID' that contains the cluster id for each
molecule

.META: dataset/train_clustered.pq
1     SMILES
2     COMPOUND_ID
3     LIBRARY_ID
4     BB1_ID
5     BB2_ID
6     BB3_ID
7     TARGET_ID
8     TARGET_VALUE
9     NTC_VALUE
10    ENRICHMENT
12    ECFP4
13    ECFP6
14    FCFP4
15    FCFP6
16    MACCS
17    RDK
18    AVALON
19    ATOMPAIR
20    TOPTOR
21    MW
22    ALOGP
23    CLUSTER_ID
*/
process assign_inference_clusters {

    memory '64 GB'
    cpus "${params.num_workers}"

    publishDir "${out_dir}",
                pattern: 'dataset/step_1/*.pq',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/step_1/test_clustered.pq'

    script:
    """
    mkdir -p dataset/step_1/

    export OMP_NUM_THREADS=${params.num_workers}

    assign_inference_clusters.py \
        input/parquet_file.pq \
        ${params.mol_fp_for_distance} \
        ${params.butina_cutoff} \
        ${params.train_data_clustering_method} \
        ${params.k_means_n_clusters} \
        dataset/step_1/test_clustered.pq \
    """

}


/*
vizualize the clusters assigned by assign_clusters(), plotting maximum n points
per cluster on reduced 2D spaces (PCA, t-SNE, UMAP) based on differqent
molecular fingerprint types
*/
process viz_clusters {

    memory '64 GB'

    publishDir "${out_dir}",
                pattern: 'dataset/step_1/*.pdf',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/step_1/train_clustered_*.pdf'

    script:
    """
    mkdir -p dataset/step_1/

    viz_clusters.py \
        input/parquet_file.pq \
        ${params.viz_cluster_max_n_points} \
        dataset/step_1/train_clustered_
    """

}


/*
vizualize the clusters assigned by assign_clusters(), plotting maximum n points
per cluster on reduced 2D spaces (PCA, t-SNE, UMAP) based on differqent
molecular fingerprint types
*/
process viz_inference_clusters {

    memory '64 GB'

    publishDir "${out_dir}",
                pattern: 'dataset/step_1/*.pdf',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/step_1/test_clustered_*.pdf'

    script:
    """
    mkdir -p dataset/step_1/

    viz_inference_clusters.py \
        input/parquet_file.pq \
        ${params.viz_cluster_max_n_points} \
        dataset/step_1/test_clustered_
    """

}


/*
make a PyTorch Dataset from the clustered parquet file, containing the
following attributes:

LABEL
ECFP4
ECFP6
FCFP4
FCFP6
MACCS
RDK
AVALON
ATOMPAIR
TOPTOR
MW
ALOGP
CLUSTER_ID

the Dataset is supposed to be used to create a PyTorch DataLoader for model
training and evaluation.
*/
process make_deldataset {

    memory '64 GB'

    publishDir "${out_dir}",
                pattern: 'dataset/step_1/*.pt',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/step_1/DELDataset_train.pt'

    script:
    """
    mkdir -p dataset/step_1

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    make_dataset.py \
        input/parquet_file.pq \
        dataset/step_1/DELDataset_train.pt
    """

}


/*
make a PyTorch Dataset from the clustered parquet file, containing the
following attributes:

LABEL
ECFP4
ECFP6
FCFP4
FCFP6
MACCS
RDK
AVALON
ATOMPAIR
TOPTOR
MW
ALOGP
CLUSTER_ID
FOLD_ID

the Dataset is supposed to be used to create a PyTorch DataLoader for model
training and evaluation.
*/
process make_strat_deldataset {

    memory '64 GB'

    publishDir "${out_dir}",
                pattern: 'dataset/step_2/*.pt',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/step_2/StratDELDataset_train.pt'

    script:
    """
    mkdir -p dataset/step_2

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    make_strat_dataset.py \
        input/parquet_file.pq \
        dataset/step_2/StratDELDataset_train.pt
    """

}


/*
make a PyTorch Dataset from the clustered parquet file, containing the
following attributes:

LABEL
ECFP4
ECFP6
FCFP4
FCFP6
MACCS
RDK
AVALON
ATOMPAIR
TOPTOR
MW
ALOGP
CLUSTER_ID

the Dataset is supposed to be used to create a PyTorch DataLoader for
inference
*/
process make_inference_deldataset {

    memory '64 GB'

    publishDir "${out_dir}",
                pattern: 'dataset/step_1/*.pt',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/step_1/DELDataset_test.pt'

    script:
    """
    mkdir -p dataset/step_1

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    make_inference_dataset.py \
        input/parquet_file.pq \
        dataset/step_1/DELDataset_test.pt
    """

}

/*
Create a parquet dataset with the 14 known compounds. We compute the
same fingerprints that are in the training and inference DEL datasets,
so that we can see how our models fare.
*/
process make_known_ligands_parquet {

    memory '2 GB'

    publishDir "${out_dir}",
                pattern: 'dataset/known_ligands/*.pq',
                mode: 'copy'

    input:
        path 'input/known_ligands.csv'

    output:
        path 'dataset/known_ligands/known_ligands.pq'

    script:
    """
    mkdir -p dataset/known_ligands

    export PYTHONPATH=${projectDir}/src:\${PYTHONPATH-}

    make_known_ligands_parquet.py \
        input/known_ligands.csv \
        dataset/known_ligands/known_ligands.pq
    """

}


/* Assign molecules from a parquet file to the clusters specified by
a centroids file. */
process assign_to_existing_clusters {

    memory '64 GB'
    cpus "${params.num_workers}"

    publishDir "${out_dir}",
                pattern: 'dataset/known_ligands/*.pq',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'
        path 'input/centroids.pkl'

    output:
        path 'dataset/known_ligands/train_clustered.pq'

    script:
    """
    mkdir -p dataset/known_ligands

    assign_to_existing_clusters.py \
        input/parquet_file.pq \
        input/centroids.pkl \
        ${params.mol_fp_for_distance} \
        ${params.butina_cutoff} \
        ${params.train_data_clustering_method} \
        dataset/known_ligands/train_clustered.pq \
    """

}

/* Create pytorch DEL dataset for known ligands */
process make_known_ligands_deldataset {

    memory '64 GB'

    publishDir "${out_dir}",
                pattern: 'dataset/known_ligands/*.pt',
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/known_ligands/DELDataset_known_ligands.pt'

    script:
    """
    mkdir -p dataset/known_ligands

    export PYTHONPATH="${projectDir}/src:\${PYTHONPATH-}"

    make_inference_dataset.py \
        input/parquet_file.pq \
        dataset/known_ligands/DELDataset_known_ligands.pt
    """

}


/*
Calculate Tanimoto similarity between two sets of fingerprints.

Takes two parquet files and a FP name. The first parquet contains the FP for
the known ligands, the second parquet is the test dataset.
Output will be a tsv file with all the compound LABELs in the second file
(the target) and two extra columns with:
1. the maximum similarity between the compound and any of the source ligands
2. the row id of the ligand that achieved the maximum similarity (0-based)
*/
process fp_similarity {
    cpus 1
    memory "16 GB"

    input:
        path "input/known_ligands.pq"
        path "input/test.pq"
        val mol_fp_for_distance

    output:
        path "dataset/test_with_dist.tsv"

    script:
        """
        mkdir -p dataset

        fp_similarity.py \
            input/known_ligands.pq \
            input/test.pq \
            $mol_fp_for_distance \
            dataset/test_with_dist.tsv
        """
}


process extract_top_smiles {
    cpus 1
    memory "2 GB"

    input:
        path "input/scoring_file.tsv"
        val scoring_column
        val top_n
        path "input/dataset.pq"

    output:
        path "dataset/smiles.txt"

    script:
    """
        mkdir -p dataset
        extract_top_smiles.py \
            input/scoring_file.tsv \
            $scoring_column \
            $top_n \
            input/dataset.pq \
            dataset/smiles.txt
    """
}
