#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
Select top hits according to DELVAEFormer
*/
process sel_n_delvaeformer_step_1 {

    memory '16 GB'
    cpus 4

    publishDir "${out_dir}",
                pattern: 'inference/step_1/sel_n/DELVAEFormer/*.csv',
                mode: 'copy'

    input:
        path "input/predictions.tsv"

    output:
        path "inference/step_1/sel_n/DELVAEFormer/TeamNonsenseMediatedDecay.csv"

    script:
    """
    mkdir -p inference/step_1/sel_n/DELVAEFormer

    export PYTHONPATH="${projectDir}/src"

    sel_n_v1.py \
        input/predictions.tsv \
        > inference/step_1/sel_n/DELVAEFormer/TeamNonsenseMediatedDecay.csv
    """

}


/*
Select top hits according to HiPreDELFormer
*/
process sel_n_hipredelformer_step_1 {

    memory '16 GB'
    cpus 4

    publishDir "${out_dir}",
                pattern: 'inference/step_1/sel_n/HiPreDELFormer/*.csv',
                mode: 'copy'

    input:
        path "input/predictions.tsv"

    output:
        path "inference/step_1/sel_n/HiPreDELFormer/TeamNonsenseMediatedDecay.csv"

    script:
    """
    mkdir -p inference/step_1/sel_n/HiPreDELFormer

    export PYTHONPATH="${projectDir}/src"

    sel_n_v1.py \
        input/predictions.tsv \
        > inference/step_1/sel_n/HiPreDELFormer/TeamNonsenseMediatedDecay.csv
    """

}

