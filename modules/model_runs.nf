#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
train and validate delvaeformer model
*/
process train_valid_delvaeformer {

    label 'lightning'

    input:
        tuple val(cluster_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    CACHEBUST=0

    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

    wandb login ${wandb_key}

    train_valid_delvaeformer.py \
        input/dataset.pt \
        ${cluster_id} \
        ${params.max_epochs} \
    """

}


/*
fit delvaeformer model
*/
process fit_delvaeformer {

    label 'lightning'

    publishDir "${out_dir}",
                pattern: 'models/*.ckpt',
                mode: 'copy'

    input:
        path "input/dataset.pt"
        val wandb_key

    output:
        path "models/delvaeformer.ckpt"

    script:
    """
    CACHEBUST=0

    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

    mkdir -p models

    wandb login ${wandb_key}

    fit_delvaeformer.py \
        input/dataset.pt \
        models/delvaeformer.ckpt \
        ${params.max_epochs}

    # TMP: this is a hack to save the model in the correct location
    #      see main.nf for details
    cp models/delvaeformer.ckpt "${out_dir}/${params.model_ckpt_suffix_delvaeformer}"
    """

}


/*
run inference with DELVAEFormer model
*/
process inference_delvaeformer {

    label 'lightning'

    input:
        path "input/dataset.pt"
        path "input/model.ckpt"

    output:
        path "inference_results.tsv"

    script:
    """
    CACHEBUST=0
    
    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

    inference_delvaeformer.py \
        input/dataset.pt \
        input/model.ckpt \
        inference_results.tsv
    """

}
