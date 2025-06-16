#!/usr/bin/env python3

import sys
from rdkit import Chem
from rdkit.Chem import AllChem

def smiles_to_3d_sdf(input_smi_file, output_sdf_file):
    """
    Converts a file of SMILES strings to a 3D SDF file.

    Args:
        input_smi_file (str): Path to the input file with one SMILES per line.
        output_sdf_file (str): Path to the output SDF file.
    """
    writer = Chem.SDWriter(output_sdf_file)
    with open(input_smi_file, 'r') as f:
        for line in f:
            smiles = line.strip()
            if not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                mol = Chem.AddHs(mol)
                AllChem.EmbedMolecule(mol, AllChem.ETKDG())
                try:
                    AllChem.UFFOptimizeMolecule(mol)
                    writer.write(mol)
                except Exception as e:
                    print(f"Could not optimize {smiles}: {e}")
    writer.close()

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python simle2sdf.py input.smi output.sdf")
    else:
        smiles_to_3d_sdf(sys.argv[1], sys.argv[2])
