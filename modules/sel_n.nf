#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
run inference with DELVAEFormer model
*/
process sel_n_v1 {

    publishDir "${out_dir}",
                pattern: 'inference/step_1/sel_n_v1/*.csv',
                mode: 'copy'

    memory '32 GB'

    label 'lightning'

    input:
        path "input/predictions.tsv"

    output:
        path "inference/step_1/sel_n_v1/TeamNonsenseMediatedDecay.csv"

    script:
    """
    mkdir -p inference/step_1/sel_n_v1
    
    export PYTHONPATH="${projectDir}/src"

    sel_n_v1.py \
        input/predictions.tsv \
        > inference/step_1/sel_n_v1/TeamNonsenseMediatedDecay.csv
    """

}
