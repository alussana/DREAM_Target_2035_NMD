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
        path 'dataset/step_1/train_clustered.pq'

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

    export PYTHONPATH="${projectDir}/src"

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

    export PYTHONPATH="${projectDir}/src"

    make_inference_dataset.py \
        input/parquet_file.pq \
        dataset/step_1/DELDataset_test.pt
    """

}

/*
Run cross validation for Wellnitz et al. 2024 model
The process expects a pytorch dataset with columns FCFP6, ATOMPAIR, LABEL, and CLUSTER_ID.
*/
process train_valid_wellnitz_2024 {
    memory '64 GB'
    cpus 8

    publishDir "${out_dir}",
                mode: 'copy'

    input:
        tuple val(cluster_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    wandb login ${wandb_key}

    export PYTHONPATH="${projectDir}/src"

    wellnitz_2024.py train_valid \
        --data input/dataset.pt \
        --val_cluster ${cluster_id}
    """
}

/*
Train the model described in Wellnitz et al. 2024 using the code they provided.
The process expects a pq file with columns FCFP6, ATOMPAIR, LABEL, and CLUSTER_ID.
*/
process train_wellnitz_2024 {
    memory '64 GB'
    cpus 8

    publishDir "${out_dir}",
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/gbt_big.pkl'

    script:
    """
    mkdir -p dataset

    wellnitz_2024.py \
        train \
        --data input/parquet_file.pq \
        --out_pkl dataset/gbt_big.pkl
    """
}

/*
Use the pre-trained model described in Wellnitz et al. 2024 to predict the
binding probabilities. The input parquet should contain columns corresponding
to the FP used in the GBT-Big model: FCFP6 and ATOMPAIR.

Refs:
- https://chemrxiv.org/engage/chemrxiv/article-details/670840a551558a15efbab1ff
- https://github.com/jimmyjbling/SGC-DEL-ML-WDR91
*/
process predict_wellnitz_2024 {
    memory '64 GB'
    cpus 1

    publishDir "${out_dir}",
                mode: 'copy'

    input:
        path 'input/gbt_big.pkl'
        path 'input/parquet_file.pq'

    output:
        path 'dataset/train_with_wellnitz_pred.pq'

    script:
    """
    mkdir -p dataset

    wellnitz_2024.py \
        predict \
        --model input/gbt_big.pkl \
        --data input/parquet_file.pq \
        --out_pkl dataset/wellnitz_pred.pkl
    """
}

process validate_wellnitz_2024 {
    memory '64 GB'
    cpus 1

    publishDir "${out_dir}",
                mode: 'copy'

    input:
        path 'input/parquet_file.pq'

    output:
        path 'dataset/train_with_wellnitz_auc.png'

    script:
    """
    mkdir -p dataset

    wellnitz_2024.py \
        validate \
        --data input/parquet_file.pq \
        --pred_column "WELLNITZ_2024_PRED" \
        --out_png dataset/train_with_wellnitz_auc.png
    """
}
