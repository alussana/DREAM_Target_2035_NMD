#!/usr/bin/env nextflow

nextflow.enable.dsl=2


/*
Select top hits according to DELVAEFormer for step 1
*/
process sel_n_delvaeformer_step_1 {

    memory '16 GB'
    cpus 4

    publishDir "${out_dir}",
                pattern: 'inference/step_1/sel_n/DELVAEFormer/*.csv',
                mode: 'copy'

    publishDir "${out_dir}",
                pattern: 'inference/step_1/sel_n/DELVAEFormer/*.pdf',
                mode: 'copy'

    input:
        path "input/predictions.tsv"

    output:
        path "inference/step_1/sel_n/DELVAEFormer/TeamNonsenseMediatedDecay.csv"
        path "inference/step_1/sel_n/DELVAEFormer/sel_200_scores_by_clusters.pdf"

    script:
    """
    mkdir -p inference/step_1/sel_n/DELVAEFormer

    export PYTHONPATH="${projectDir}/src"

    sel_n_v1.py \\
        input/predictions.tsv \\
        inference/step_1/sel_n/DELVAEFormer/sel_200_scores_by_clusters.pdf \\
        > inference/step_1/sel_n/DELVAEFormer/TeamNonsenseMediatedDecay.csv
    """

}


/*
Select top hits according to DELVAEFormer for step 2
*/
process sel_n_delvaeformer_step_2 {

    memory '16 GB'
    cpus 4

    publishDir "${out_dir}",
                pattern: 'inference/step_2/sel_n/DELVAEFormer/*.csv',
                mode: 'copy'

    publishDir "${out_dir}",
                pattern: 'inference/step_2/sel_n/DELVAEFormer/*.pdf',
                mode: 'copy'

    input:
        path "input/predictions.tsv"

    output:
        path "inference/step_2/sel_n/DELVAEFormer/TeamNonsenseMediatedDecay.csv"
        path "inference/step_2/sel_n/DELVAEFormer/sel_50_scores_by_clusters.pdf"

    script:
    """
    mkdir -p inference/step_2/sel_n/DELVAEFormer

    export PYTHONPATH="${projectDir}/src"

    sel_n_v2.py \\
        input/predictions.tsv \\
        inference/step_2/sel_n/DELVAEFormer/sel_50_scores_by_clusters.pdf \\
        > inference/step_2/sel_n/DELVAEFormer/TeamNonsenseMediatedDecay.csv
    """

}


/*
Select top hits according to HiPreDELFormer for step 2
*/
process sel_n_hipredelformer_step_2 {

    memory '16 GB'
    cpus 4

    publishDir "${out_dir}",
                pattern: 'inference/step_2/sel_n/HiPreDELFormer/*.csv',
                mode: 'copy'

    publishDir "${out_dir}",
                pattern: 'inference/step_2/sel_n/HiPreDELFormer/*.pdf',
                mode: 'copy'

    input:
        path "input/predictions.tsv"

    output:
        path "inference/step_2/sel_n/HiPreDELFormer/TeamNonsenseMediatedDecay.csv"
        path "inference/step_2/sel_n/HiPreDELFormer/sel_50_scores_by_clusters.pdf"

    script:
    """
    mkdir -p inference/step_2/sel_n/HiPreDELFormer

    export PYTHONPATH="${projectDir}/src"

    sel_n_v2.py \\
        input/predictions.tsv \\
        inference/step_2/sel_n/HiPreDELFormer/sel_50_scores_by_clusters.pdf \\
        > inference/step_2/sel_n/HiPreDELFormer/TeamNonsenseMediatedDecay.csv
    """

}

    


