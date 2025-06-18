#!/usr/bin/env python3

from rdkit.Chem import Descriptors, RDKFingerprint, AllChem, MolFromSmiles, MACCSkeys
from rdkit.Avalon import pyAvalonTools
import sys
import polars as pl
import numpy as np

def calculate_fingerprints(ligands):
    smiles = ligands["smiles"]
    mols = [MolFromSmiles(s) for s in smiles]
    invgen = AllChem.GetMorganFeatureAtomInvGen()
    ecfp4_gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    fcfp4_gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=invgen)
    ecfp6_gen = AllChem.GetMorganGenerator(radius=3, fpSize=2048)
    fcfp6_gen = AllChem.GetMorganGenerator(radius=3, fpSize=2048, atomInvariantsGenerator=invgen)
    toptor_gen = AllChem.GetTopologicalTorsionGenerator(fpSize=2048)
    rdk_gen = AllChem.GetRDKitFPGenerator(fpSize=2048)
    atompair_gen = AllChem.GetAtomPairGenerator(fpSize=2048)
    
    data = {
        "RandomID": ligands["ID"],
        "ECFP4": [np.array(ecfp4_gen.GetCountFingerprintAsNumPy(mol), dtype=np.int32) for mol in mols],
        "ECFP6": [np.array(ecfp6_gen.GetCountFingerprintAsNumPy(mol), dtype=np.int32) for mol in mols],
        "FCFP4": [np.array(fcfp4_gen.GetCountFingerprintAsNumPy(mol), dtype=np.int32) for mol in mols],
        "FCFP6": [np.array(fcfp6_gen.GetCountFingerprintAsNumPy(mol), dtype=np.int32) for mol in mols],
        "TOPTOR": [np.array(toptor_gen.GetCountFingerprintAsNumPy(mol), dtype=np.int32) for mol in mols],
        "MACCS": [np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.int32) for mol in mols],
        "RDK": [np.array(rdk_gen.GetCountFingerprintAsNumPy(mol), dtype=np.int32) for mol in mols],
        "AVALON": [np.array(pyAvalonTools.GetAvalonCountFP(mol, nBits=2048).ToList(), dtype=np.int32) for mol in mols],
        "ATOMPAIR": [np.array(atompair_gen.GetCountFingerprintAsNumPy(mol), dtype=np.int32) for mol in mols],
        "MW": [Descriptors.MolWt(mol) for mol in mols],
        "AlogP": [round(Descriptors.MolLogP(mol), 1) for mol in mols],
        "LABEL": 1,
    }
    return pl.DataFrame(data)


if __name__ == "__main__":
    # Parse command line arguments
    input_ligands = sys.argv[1]
    out_pt = sys.argv[2]
    
    ligands = pl.read_csv(input_ligands)
    df = calculate_fingerprints(ligands)
    # Write the DataFrame to a Parquet file
    df.write_parquet(out_pt)
