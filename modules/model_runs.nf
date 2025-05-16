#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
train and validate DALVAE model
*/
process train_valid_dalvae {

    label 'lightning'

    input:
        tuple val(cluster_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    wandb login ${wandb_key}

    train_valid_DELVAE.py \
        input/dataset.pt \
        ${cluster_id}
    """

}