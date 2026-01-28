#!/usr/bin/env nextflow

nextflow.enable.dsl=2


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

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    wellnitz_2024.py train_valid \
        --data input/dataset.pt \
        --val_cluster ${cluster_id}
    """
}


/*
fit wellnitz 2024 model
*/
process fit_wellnitz_2024 {

    memory '64 GB'
    cpus 8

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
    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    mkdir -p models

    wandb login ${wandb_key}

    wellnitz_2024.py train \
        --data input/dataset.pt \
        --out_pkl models/wellnitz_2024.pkl
    """
}


/*
Run inference with Wellnitz model
*/
process inference_wellnitz_2024 {

    input:
        path "input/dataset.pt"
        path "input/model.pkl"

    output:
        path "inference_results.tsv"

    script:
    """
    export PYTHONPATH="${projectDir}/src:\${PYTHONPATH-}"

    wellnitz_2024.py predict \
        --data input/dataset.pt \
        --model input/model.pkl \
        --out_tsv inference_results.tsv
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

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    wandb login ${wandb_key}

    train_valid_delvaeformer.py \
        input/dataset.pt \
        ${cluster_id} \
        ${params.max_epochs} \
    """
}


/*
train and validate delvaeformer model
*/
process strat_train_valid_delvaeformer {

    label 'lightning'

    input:
        tuple val(fold_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    CACHEBUST=0

    export TORCH_HOME=${torch_cache_dir}

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    wandb login ${wandb_key}

    strat_train_valid_delvaeformer.py \
        input/dataset.pt \
        ${fold_id} \
        ${params.max_epochs} \
    """
}


/*
train and validate hipredelformer model
*/
process train_valid_hipredelformer {

    label 'lightning'

    input:
        tuple val(cluster_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    CACHEBUST=0

    export TORCH_HOME=${torch_cache_dir}

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    wandb login ${wandb_key}

    train_valid_hipredelformer.py \
        input/dataset.pt \
        ${cluster_id} \
        ${params.max_epochs} \
    """
}

/*
train and validate hipredelformer model
*/
process strat_train_valid_hipredelformer {

    label 'lightning'

    input:
        tuple val(fold_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    CACHEBUST=0

    export TORCH_HOME=${torch_cache_dir}

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    wandb login ${wandb_key}

    strat_train_valid_hipredelformer.py \
        input/dataset.pt \
        ${fold_id} \
        ${params.max_epochs} \
    """
}


/*
train and validate clara model
*/
process train_valid_clara {

    label 'lightning'

    input:
        tuple val(cluster_id),
              file("input/dataset.pt")
        val wandb_key

    script:
    """
    CACHEBUST=0

    export TORCH_HOME=${torch_cache_dir}

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    wandb login ${wandb_key}

    train_valid_clara.py \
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
    
    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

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
fit hipredelformer model
*/
process fit_hipredelformer {

    label 'lightning'

    publishDir "${out_dir}",
                pattern: 'models/*.ckpt',
                mode: 'copy'

    input:
        path "input/dataset.pt"
        val wandb_key

    output:
        path "models/hipredelformer.ckpt"

    script:
    """
    CACHEBUST=0

    export TORCH_HOME=${torch_cache_dir}

    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi

    mkdir -p models

    wandb login ${wandb_key}

    fit_hipredelformer.py \
        input/dataset.pt \
        models/hipredelformer.ckpt \
        ${params.max_epochs}

    # TMP: this is a hack to save the model in the correct location
    #      see main.nf for details
    cp models/hipredelformer.ckpt "${out_dir}/${params.model_ckpt_suffix_hipredelformer}"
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
    
    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi 

    inference_delvaeformer.py \
        input/dataset.pt \
        input/model.ckpt \
        inference_results.tsv
    """
}


/*
run inference with HiPreDELFormer model
*/
process inference_hipredelformer {
    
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
    
    if [ -z "\${PYTHONPATH:-}" ]; then \\
        export PYTHONPATH="${projectDir}/src"; \\
    else \\
        export PYTHONPATH="${projectDir}/src:\$PYTHONPATH"; \\
    fi 

    inference_hipredelformer.py \
        input/dataset.pt \
        input/model.ckpt \
        inference_results.tsv
    """
}
