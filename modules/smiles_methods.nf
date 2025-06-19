#!/usr/bin/env nextflow

nextflow.enable.dsl=2

/*
Convert SMILES into SDF (3D coordinates).

Takes a file with a list of smiles (one for each line) and returns an SDF file.
*/
process smiles2sdf {
    cpus 1
    memory "1 GB"

    input:
        path "smiles.txt"

    output:
        path "ligands.sdf"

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
    label "H100"
    cpus 8

    input:
        path "protein.pdb"
        path "ligands.sdf"

    output:
        path "ligands_scored.sdf.gz"

    container 'docker://gnina/gnina:v1.3.1'

    script:
    """
    gnina \
        --receptor protein.pdb \
        --ligand ligands.sdf \
        --autobox_ligand protein.pdb \
        -o ligands_scored.sdf.gz \
        --exhaustiveness 32 \
        --num_modes 1 \
        --cpu 8
    """
}
