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
    CACHEBUST=42
    
    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    wandb login ${wandb_key}

    train_valid_DELVAE.py \
        input/dataset.pt \
        ${cluster_id} \
        ${params.max_epochs} \
    """

}


/*
fit DALVAE model
*/
process fit_delvae {

    label 'lightning'

    publishDir "${out_dir}",
                pattern: 'models/*.ckpt',
                mode: 'copy'

    input:
        path "input/dataset.pt"
        val wandb_key

    output:
        path "models/delvae.ckpt"

    script:
    """
    CACHEBUST=42

    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    mkdir -p models

    wandb login ${wandb_key}

    fit_DELVAE.py \
        input/dataset.pt \
        models/delvae.ckpt \
        ${params.max_epochs}

    # TMP: this is a hack to save the model in the correct location
    #      see main.nf for details
    #cp models/delvae.ckpt "${out_dir}/${params.model_ckpt_suffix_delvae}"
    """

}


/*
run inference with DALVAE model
*/
process inference_dalvae {

    label 'lightning'

    input:
        path "input/dataset.pt"
        path "input/model.ckpt"

    output:
        path "inference_results.tsv"

    script:
    """
    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    inference_DELVAE.py \
        input/dataset.pt \
        input/model.ckpt \
        > inference_results.tsv
    """

}