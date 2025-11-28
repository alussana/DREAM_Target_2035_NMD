#!/usr/bin/env nextflow

nextflow.enable.dsl=2

process extract_all_smiles {
    cpus 1
    memory "1 GB"

    input:
        path "input/scoring_file.tsv"
        val scoring_column
        path "input/dataset.pq"

    output:
        path "dataset/smiles.txt"

    script:
    """
    mkdir -p dataset
    extract_all_smiles.py \
        input/scoring_file.tsv \
        $scoring_column \
        input/dataset.pq \
        dataset/smiles.txt
    """
}

/*
Convert SMILES into SDF (3D coordinates).

Takes a file with a list of smiles (one for each line) and returns an SDF file.
*/
process smiles2sdf {
    cpus 1
    memory "1 GB"

    input:
        tuple val(split_id), path("smiles.txt")

    output:
        tuple val(split_id), path("ligands.sdf"), path("smiles.txt")

    script:
    """
    smiles2sdf.py smiles.txt ligands.sdf
    """
}


/*
Run GNINA, a deep learning framework for molecular docking.

Refs:
- https://github.com/gnina/gnina

*/
process run_gnina {
    // Ran out of memory on A100
    label "gnina"
    publishDir "${out_dir}",
                mode: 'copy'

    input:
        tuple path("protein.pdb"), val(split_id), path("ligands.sdf"), path("smiles.txt")

    output:
        path "dataset/gnina/${split_id}.results.sdf.gz"
        path "dataset/gnina/${split_id}.input.sdf"
        path "dataset/gnina/${split_id}.input.smiles"

    container 'docker://gnina/gnina:v1.3.1'

    script:
    """
    mkdir -p dataset/gnina
    cp ligands.sdf dataset/gnina/${split_id}.input.sdf
    cp smiles.txt dataset/gnina/${split_id}.input.smiles
    gnina \
        --receptor protein.pdb \
        --ligand ligands.sdf \
        --autobox_ligand protein.pdb \
        -o dataset/gnina/${split_id}.results.sdf.gz \
        --exhaustiveness 8 \
        --num_modes 1 \
        --cpu ${task.cpus}
    """
}

process combine_gnina_results {
    cpus 1
    memory "2 GB"
    executor "local"

    input:
        tuple path("input/results.sdf.gz"), path("input/ligands.sdf"), path("input/smiles.txt")

    output:
        path "scores.tsv"

    script:
    """
    paste \
        input/smiles.txt \
        <(zgrep -A 1 --no-group-separator -e '<minimizedAffinity>' input/results.sdf.gz | grep -v '^>') \
        <(zgrep -A 1 --no-group-separator -e '<CNNscore>' input/results.sdf.gz | grep -v '^>') \
        <(zgrep -A 1 --no-group-separator -e '<CNN_VS>' input/results.sdf.gz | grep -v '^>') \
        <(zgrep -A 1 --no-group-separator -e '<CNNaffinity_variance>' input/results.sdf.gz | grep -v '^>') \
        > scores.tsv
    """
}

process integrate_gnina_with_pred {
    publishDir "${out_dir}",
                mode: 'copy'

    input:
        path "input/gnina_scores.tsv"
        path "input/test.pq"
        path "input/pred.tsv"

    output:
        path "dataset/step_2/inference/del_gnina_inference_results.tsv"

    script:
    """
        mkdir -p dataset/step_2/inference
        integrate_gnina_with_pred.py \
            input/gnina_scores.tsv \
            input/test.pq \
            input/pred.tsv \
            dataset/step_2/inference/del_gnina_inference_results.tsv
    """
}
