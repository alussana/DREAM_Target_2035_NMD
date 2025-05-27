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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

    wandb login ${wandb_key}

    train_valid_delformer.py \
        input/dataset.pt \
        ${cluster_id} \
        ${params.max_epochs} \
    """

}


/*
Run cross validation for Wellnitz et al. 2024 model
The process expects a pytorch dataset with columns FCFP6, ATOMPAIR, LABEL, and CLUSTER_ID.

Refs:
- https://chemrxiv.org/engage/chemrxiv/article-details/670840a551558a15efbab1ff
- https://github.com/jimmyjbling/SGC-DEL-ML-WDR91
*/
process train_valid_wellnitz_2024 {
    memory '64 GB'
    cpus 8

    input:
        tuple val(cluster_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    wandb login ${wandb_key}

    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

    wellnitz_2024.py train_valid \
        --data input/dataset.pt \
        --val_cluster ${cluster_id}
    """
}


process train_valid_svm {
    memory '64 GB'
    cpus 8

    input:
        tuple val(cluster_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    wandb login ${wandb_key}

    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

    delsvm.py train_valid \
        --data input/dataset.pt \
        --val_cluster ${cluster_id}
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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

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


/* fit wellnitz 2024 model */
process fit_wellnitz_2024 {

    publishDir "${out_dir}",
                pattern: 'models/*.pkl',
                mode: 'copy'

    input:
        path "input/dataset.pt"
        val wandb_key

    output:
        path "models/wellnitz_2024.pkl"

    script:
    """
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

    mkdir -p models

    wandb login ${wandb_key}

    wellnitz_2024.py train \
        --data input/dataset.pt \
        --out_pkl models/wellnitz_2024.pkl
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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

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
    
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"

    inference_delformer.py \
        input/dataset.pt \
        input/model.ckpt \
        inference_results.tsv
    """

}

/* Run inference with Wellnitz model */
process inference_wellnitz_2024 {

    publishDir "${out_dir}",
                pattern: 'models/*.tsv',
                mode: 'copy'

    input:
        path "input/dataset.pt"
        path "input/model.pkl"

    output:
        path "inference_results.tsv"

    script:
    """
    export PYTHONPATH="${projectDir}/src:$PYTHONPATH"
    wellnitz_2024.py predict \
        --data input/dataset.pt \
        --model input/model.pkl \
        --out_tsv inference_results.tsv
    """

}
