#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
train and validate delvae model
*/
process train_valid_delvae {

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

    train_valid_delvae.py \
        input/dataset.pt \
        ${cluster_id} \
        ${params.max_epochs} \
    """

}


/*
train and validate delvaefp model
*/
process train_valid_delvaefp {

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

    train_valid_delvaefp.py \
        input/dataset.pt \
        ${cluster_id} \
        ${params.max_epochs} \
    """

}


/*
train and validate delformer model
*/
process train_valid_delformer {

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

    train_valid_delformer.py \
        input/dataset.pt \
        ${cluster_id} \
        ${params.max_epochs} \
    """

}


/*
fit delvae model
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

    fit_delvae.py \
        input/dataset.pt \
        models/delvae.ckpt \
        ${params.max_epochs}

    # TMP: this is a hack to save the model in the correct location
    #      see main.nf for details
    #cp models/delvae.ckpt "${out_dir}/${params.model_ckpt_suffix_delvae}"
    """

}


/*
fit delvaefp model
*/
process fit_delvaefp {

    label 'lightning'

    publishDir "${out_dir}",
                pattern: 'models/*.ckpt',
                mode: 'copy'

    input:
        path "input/dataset.pt"
        val wandb_key

    output:
        path "models/delvaefp.ckpt"

    script:
    """
    CACHEBUST=42

    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    mkdir -p models

    wandb login ${wandb_key}

    fit_delvaefp.py \
        input/dataset.pt \
        models/delvaefp.ckpt \
        ${params.max_epochs}

    # TMP: this is a hack to save the model in the correct location
    #      see main.nf for details
    #cp models/delvaefp.ckpt "${out_dir}/${params.model_ckpt_suffix_delvaefp}"
    """

}


/*
fit delformer model
*/
process fit_delformer {

    label 'lightning'

    publishDir "${out_dir}",
                pattern: 'models/*.ckpt',
                mode: 'copy'

    input:
        path "input/dataset.pt"
        val wandb_key

    output:
        path "models/delformer.ckpt"

    script:
    """
    CACHEBUST=42

    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    mkdir -p models

    wandb login ${wandb_key}

    fit_delformer.py \
        input/dataset.pt \
        models/delformer.ckpt \
        ${params.max_epochs}

    # TMP: this is a hack to save the model in the correct location
    #      see main.nf for details
    #cp models/delformer.ckpt "${out_dir}/${params.model_ckpt_suffix_delformer}"
    """

}


/*
run inference with DELVAE model
*/
process inference_delvae {

    label 'lightning'

    input:
        path "input/dataset.pt"
        path "input/model.ckpt"

    output:
        path "inference_results.tsv"

    script:
    """
    CACHEBUST=42
    
    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    inference_delvae.py \
        input/dataset.pt \
        input/model.ckpt \
        inference_results.tsv
    """

}


/*
run inference with delvaefp model
*/
process inference_delvaefp {

    label 'lightning'

    input:
        path "input/dataset.pt"
        path "input/model.ckpt"

    output:
        path "inference_results.tsv"

    script:
    """
    CACHEBUST=42
    
    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    inference_delvaefp.py \
        input/dataset.pt \
        input/model.ckpt \
        inference_results.tsv
    """

}


/*
run inference with delformer model
*/
process inference_delformer {

    label 'lightning'

    input:
        path "input/dataset.pt"
        path "input/model.ckpt"

    output:
        path "inference_results.tsv"

    script:
    """
    CACHEBUST=42
    
    export TORCH_HOME=${torch_cache_dir}
    
    export PYTHONPATH="${projectDir}/src"

    inference_delformer.py \
        input/dataset.pt \
        input/model.ckpt \
        inference_results.tsv
    """

}