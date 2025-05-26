#!/usr/bin/env python3

"""
Most of this code code comes from https://github.com/jimmyjbling/SGC-DEL-ML-WDR91.
Modifications:
- Added the `screen_fingerprints` method to the Model class
- Added the prdedict, train, validate, cv, and main functions (WIP)

For convenience, this script only works with the GBT-Big model, which uses three
predictors: FCFP6, binary FCFP6, and ATOMPAIR. Thus, the parquet files
need to have, at a minimum, two columns, 'FCFP6' and 'ATOMPAIR'.
"""

import argparse
import abc
import inspect
import os
from copy import deepcopy
from functools import partial
from time import time
import sys
from typing import Dict, Union, Optional, List, Callable
import pickle

import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier

#rdkit imports
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import AllChem, rdMolDescriptors, MolFromSmiles
from rdkit.Chem import RDKFingerprint

# for validation (maybe not all used atm)
from sklearn.metrics import precision_score, recall_score, roc_auc_score, balanced_accuracy_score, \
    average_precision_score, roc_curve, precision_score, f1_score, accuracy_score, \
    precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from tqdm import tqdm
import matplotlib.pyplot as plt
import wandb
from wandb.integration.lightgbm import wandb_callback, log_summary
import torch


# Some quick helper func to make things easier

def to_1d_array(arr):
    return np.atleast_1d(arr)


def to_array(arr):
    return np.array(arr)


def to_list(obj):
    if isinstance(obj, list):
        return obj
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, str):
        return [obj]
    elif not hasattr(obj, "__iter__"):
        return [obj]
    else:
        return list(obj)


# some custom metrics on early enrichment
# (from https://chemrxiv.org/engage/chemrxiv/article-details/6585ddc19138d23161476eb1)

def plate_ppv(y, y_pred, top_n: int = 128):
    y_pred = np.atleast_1d(y_pred)
    y = np.atleast_1d(y)
    _tmp = np.vstack((y, y_pred)).T[y_pred.argsort()[::-1]][:top_n, :]
    _tmp = _tmp[np.where(_tmp[:, 1] > 0.5)[0]].copy()
    return np.sum(_tmp[:, 0]) / len(_tmp)


def diverse_plate_ppv(y, y_pred, clusters: list, top_n_per_group: int = 15):
    df = pd.DataFrame({"pred": y_pred, "real": y, "CLUSTER_ID": clusters})
    df_groups = df.groupby("CLUSTER_ID")

    _vals = []
    for group, idx in df_groups.groups.items():
        _tmp = df.iloc[idx].copy()
        if sum(df.iloc[idx]["pred"] > 0.5) == 0:
            continue
        _tmp = _tmp[_tmp["pred"] > 0.5].copy()
        _tmp = np.vstack((_tmp["real"].to_numpy(), _tmp["pred"].to_numpy())).T[_tmp["pred"].to_numpy().argsort()[::-1]][:top_n_per_group, :]
        _val = np.sum(_tmp[:, 0]) / len(_tmp)
        _vals.append(_val)

    return np.mean(_vals)


# some functions for generating the chemical fingerprints
class Basefpfunc(abc.ABC):
    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._func = None

    def __call__(self, chemicals, *args, **kwargs):
        return to_array([list(self._func(MolFromSmiles(c))) for c in to_1d_array(chemicals)])

    def __eq__(self, other):
        if isinstance(other, Basefpfunc):
            if inspect.signature(self._func).parameters == inspect.signature(other).parameters:
                return True
        return False

    def to_dict(self):
        _signature = inspect.signature(self._func)
        args = {
            k: v.default
            for k, v in _signature.parameters.items()
            if v.default is not inspect.Parameter.empty
        }
        args['name'] = self._func.func.__name__
        return args

    @property
    def __name__(self):
        return self._func.func.__name__


class ECFP4(Basefpfunc):
    def __init__(self):
        super().__init__(**{"radius": 2, "nBits": 2048, "useFeatures": False})
        self._func = partial(AllChem.GetHashedMorganFingerprint, **self._kwargs)


class ECFP6(Basefpfunc):
    def __init__(self):
        super().__init__(**{"radius": 3, "nBits": 2048, "useFeatures": False})
        self._func = partial(AllChem.GetHashedMorganFingerprint, **self._kwargs)


class FCFP4(Basefpfunc):
    def __init__(self):
        super().__init__(**{"radius": 2, "nBits": 2048, "useFeatures": True})
        self._func = partial(AllChem.GetHashedMorganFingerprint, **self._kwargs)


class FCFP6(Basefpfunc):
    def __init__(self):
        super().__init__(**{"radius": 3, "nBits": 2048, "useFeatures": True})
        self._func = partial(AllChem.GetHashedMorganFingerprint, **self._kwargs)


class BinaryECFP4(Basefpfunc):
    def __init__(self):
        super().__init__(**{"radius": 2, "nBits": 2048, "useFeatures": False})
        self._func = partial(AllChem.GetMorganFingerprintAsBitVect, **self._kwargs)


class BinaryECFP6(Basefpfunc):
    def __init__(self):
        super().__init__(**{"radius": 3, "nBits": 2048, "useFeatures": False})
        self._func = partial(AllChem.GetMorganFingerprintAsBitVect, **self._kwargs)


class BinaryFCFP4(Basefpfunc):
    def __init__(self):
        super().__init__(**{"radius": 2, "nBits": 2048, "useFeatures": True})
        self._func = partial(AllChem.GetMorganFingerprintAsBitVect, **self._kwargs)


class BinaryFCFP6(Basefpfunc):
    def __init__(self):
        super().__init__(**{"radius": 3, "nBits": 2048, "useFeatures": True})
        self._func = partial(AllChem.GetMorganFingerprintAsBitVect, **self._kwargs)


class MACCS(Basefpfunc):
    def __init__(self):
        super().__init__()
        self._func = partial(rdMolDescriptors.GetMACCSKeysFingerprint, **self._kwargs)


class RDK(Basefpfunc):
    def __init__(self):
        super().__init__(**{"fpSize": 2048})
        self._func = partial(RDKFingerprint, **self._kwargs)


class Avalon(Basefpfunc):
    def __init__(self):
        super().__init__(**{"nBits": 2048})
        self._func = partial(pyAvalonTools.GetAvalonCountFP, **self._kwargs)


class AtomPair(Basefpfunc):
    def __init__(self):
        super().__init__(**{"nBits": 2048})
        self._func = partial(rdMolDescriptors.GetHashedAtomPairFingerprint, **self._kwargs)


class TopTor(Basefpfunc):
    def __init__(self):
        super().__init__(**{"nBits": 2048})
        self._func = partial(AllChem.GetHashedTopologicalTorsionFingerprint, **self._kwargs)


FPS_FUNCS = {'2048-ECFP4': ECFP4(),
             '2048-ECFP6': ECFP6(),
             '2048-FCFP4': FCFP4(),
             '2048-FCFP6': FCFP6(),
             '2048-bECFP4': BinaryECFP4(),
             '2048-bECFP6': BinaryECFP6(),
             '2048-bFCFP4': BinaryFCFP4(),
             '2048-bFCFP6': BinaryFCFP6(),
             'MACCS FP': MACCS(),
             'RDK FP': RDK(),
             'Avalon FP': Avalon(),
             'Atom Pair FP': AtomPair(),
             'Topological Torsion FP': TopTor()}


# this is some very unoptimized code, but the pickled model is built around it so I left it as is
# even if it lacks some efficiency and readability
class Model:
    def __init__(self):
        self._models = [[]]
        self._train_preds = []
        self._bayes = None
        self._fit = False
        self._ensemble = 0
        self._fp_func = []

    def fit(
            self,
            train_data: Dict[str, Union[npt.NDArray, str]],
            binary_labels: Union[npt.NDArray, str],
            clusters: Optional[Union[npt.NDArray, str]] = None,
            ensemble: int = 1,
    ):
        """
        Fit the model
        :param train_data:
            should be a a dictionary where the key is the fingerprint type
            (see the `FPS_FUNCS` dict for names) and the val the path to a pickle
            or the loaded numpy array of the fingerprints

            Will make a separate model for each fingerprint type and mate. So if you set ensemble to 5
            use 4 different FPs, you will have 5 x 4 = 20 models
        :param binary_labels:
            the path to a pickle or the loaded numpy array of the binary labels
        :param clusters:
            the path to a pickle or the loaded numpy array of the cluster IDs
            not used if ensemble is <= 1
        :param ensemble:
            number of ensembles mates to use. Default is 1 (no ensemble)
        :return:
        """
        # load in pickles in needed
        for key, val in train_data.items():
            if isinstance(val, str):
                train_data[key] = pickle.load(open(val, "rb"))

        if isinstance(binary_labels, str):
            y = pickle.load(open(binary_labels, "rb"))
        else:
            y = binary_labels

        # save the fingerprints used for later
        self._fp_func = list(train_data.keys())

        if ensemble > 1:
            mates = []

            # load in cluster data
            if isinstance(clusters, str):
                clusters = pickle.load(open(clusters, "rb"))

            s = StratifiedGroupKFold(n_splits=ensemble, shuffle=True)
            for i, (train_idx, test_idx) in tqdm(enumerate(s.split(train_data[self._fp_func[0]], y, clusters)), desc="Doing Folds"):
                y_train = y[train_idx]
                models = []
                for _, x_data in train_data.items():
                    clf = LGBMClassifier(n_estimators=150, n_jobs=-1)
                    clf.fit(x_data[train_idx], y_train)
                    models.append(deepcopy(clf))
                mates.append(models)
            self._models = deepcopy(mates)
        else:
            for _, x_train in train_data.items():
                clf = LGBMClassifier(n_estimators=150, n_jobs=-1)
                clf.fit(x_train, y)
                self._models[0].append(deepcopy(clf))

        self._fit = True
        self._ensemble = ensemble

    def screen(self, filepath, outpath: Optional[str] = None):
        """
        Screening a file of SMILES and returns predictions
        pred value will the be probability the model thinks something is active
        conf value is the confidence the model has in its predicted probability

        assumes you are using a smi file, so its tab delimited and first column is SMILES second is Name/ID

        :param filepath: path the .smi file to screen
        :param outpath: name of output file
        """

        if outpath is None:
            outpath = os.path.abspath(filepath).split('.')[0] + ".PREDS"

        with open(outpath, "w") as outfile:
            outfile.write("ID\tSMILES\tPRED\tCONF\n")

        with open(filepath, "r") as f:
            names = []
            smiles = []

            for i, line in tqdm(enumerate(f)):
                splits = line.split("\t")
                smiles.append(splits[0].strip())
                if len(splits) > 1:
                    names.append(splits[1].strip())
                else:
                    names.append(i)

                if ((i+1) % 100) == 0:
                    preds, confs = self.screen_smiles(smiles)
                    with open(outpath, "a") as f2:
                        for n, s, p, c in zip(names, smiles, preds, confs):
                            f2.write(f"{n}\t{s}\t{round(float(p), 4)}\t{round(float(c), 4)}\n")
                        names = []
                        smiles = []

            # catch the last batch
            if len(smiles) != 0:
                preds, confs = self.screen_smiles(smiles)
                with open(outpath, "a") as f2:
                    for n, s, p, c in zip(names, smiles, preds, confs):
                        f2.write(f"{n}\t{s}\t{round(float(p), 4)}\t{round(float(c), 4)}\n")

    def screen_smiles(self, smis: list[str]):
        """
        Screens a list of smiles and returns predictions and confidences
        :param smis:
        :return:
        """
        fps = []
        for _fp in self._fp_func:
            fps.append(list(FPS_FUNCS[_fp](smis)))
        return self.screen_fingerprints(fps)

    def screen_fingerprints(self, fps: list[np.array]):
        """
        Screens a list of fingerprints. The outer list has one element for each
        FP type (i.e. self._fp_func), each element is a 2d numpy array with nsamples rows.

        E.g. the model was trained with ["RDK FP", "2048-bECFP6"] fingerprints and we want to predict 3 fingerprints. The input to this function should be a list of two elements, the first containing three rows with RDK fingerprints, the second containing three rows with 2048-bECFP6 fingerprints, kind of like this:
        fps = [
            [
                array([0, 1, ..., 0]),
                array([0, 0, ..., 1]),
                array([1, 1, ..., 0]),
            ],
            [
                array([1, 0, ..., 2]),
                array([0, 0, ..., 0]),
                array([1, 0, ..., 0]),
            ],
        ]
        """
        test_preds = []
        for i_model in range(self._ensemble):
            for clf, fp in zip(self._models[i_model], fps):
                test_preds.append(clf.predict_proba(fp)[:, 1])
        test_preds = np.array(test_preds).T
        preds = test_preds.mean(axis=1)
        confs = test_preds.std(axis=1)
        return preds, confs

    def cv(
            self,
            train_data: Dict[str, Union[npt.NDArray, str]],
            binary_labels: Union[npt.NDArray, str],
            clusters: Union[npt.NDArray, str],
            ensemble: int = 1,
    ):
        """
        Fit the model
        :param train_data:
            should be a a dictionary where the key is the fingerprint type
            (see the `FPS_FUNCS` dict for names) and the val the path to a pickle
            or the loaded numpy array of the fingerprints

            Will make a separate model for each fingerprint type and mate. So if you set ensemble to 5
            use 4 different FPs, you will have 5 x 4 = 20 models
        :param binary_labels:
            the path to a pickle or the loaded numpy array of the binary labels
        :param clusters:
            the path to a pickle or the loaded numpy array of the cluster IDs
            not used if ensemble is <= 1
        :param ensemble:
            number of ensembles mates to use. Default is 1 (no ensemble)
        :return:
        """
        # load in pickles in needed
        for key, val in train_data.items():
            if isinstance(val, str):
                train_data[key] = pickle.load(open(val, "rb"))

        if isinstance(binary_labels, str):
            y = np.array(pickle.load(open(binary_labels, "rb")))
        else:
            y = np.array(binary_labels)

        # load in cluster data
        if isinstance(clusters, str):
            clusters = pickle.load(open(clusters, "rb"))

        overall_res_ensemble = {
            "fit_time": [],
            "pred_time": [],
            "precision": [],
            "recall": [],
            "balanced_accuracy": [],
            "AUC_PR": [],
            "AUC_ROC": [],
            "PlatePPV": [],
            "DivPlatePPV": []
        }

        s = StratifiedShuffleSplit(test_size=0.2)

        for i, (train_idx, test_idx) in tqdm(enumerate(s.split(list(train_data.values())[0], y, clusters)), desc="Doing Folds"):
            y_train = y[train_idx]
            y_test = y[test_idx]

            train_clusters = clusters[train_idx]

            mates = []
            all_train_preds = []

            t0 = time()
            for _, x_train_ in train_data.items():
                x_train = x_train_[train_idx]
                if ensemble > 1:
                    # this is the ensemble builder
                    # should have done this so I could have reused the fit func but too late lol
                    s2 = StratifiedGroupKFold(n_splits=ensemble, shuffle=True)
                    models = []
                    train_preds = []

                    for ii, (train_idx2, test_idx2) in tqdm(enumerate(s2.split(x_train, y_train, train_clusters)), desc="Doing ensemble"):
                        clf = LGBMClassifier(n_estimators=150, n_jobs=-1)
                        x_train2 = x_train[train_idx2]
                        y_train2 = y_train[train_idx2]
                        clf.fit(x_train2, y_train2)
                        models.append(deepcopy(clf))
                        train_preds.append(clf.predict_proba(x_train)[:, 1])
                    mates.append(models)
                    all_train_preds.append(train_preds)

                else:
                    clf = LGBMClassifier(n_estimators=150, n_jobs=-1)
                    clf.fit(x_train, y_train)
                    mates.append([deepcopy(clf)])
                    all_train_preds.append([clf.predict_proba(x_train)[:, 1]])
            fit_time = time() - t0

            t0 = time()
            test_preds = []
            for clf_group, (_, x_test) in zip(mates, train_data.items()):
                x_test = x_test[test_idx]
                for clf in clf_group:
                    clf.predict_proba(x_test)
                    test_preds.append(clf.predict_proba(x_test)[:, 1])
            test_preds = np.array(test_preds).T
            pred_time = time() - t0

            preds = test_preds.mean(axis=1)
            discrete_preds = (preds > 0.3).astype(int)

            ppv = precision_score(y_test, discrete_preds)
            recall = recall_score(y_test, discrete_preds)
            auc_roc = roc_auc_score(y_test, preds)
            ba = balanced_accuracy_score(y_test, discrete_preds)
            auc_pr = average_precision_score(y_test, preds)
            p_ppv = plate_ppv(y_test, preds, top_n=128)
            dp_ppv = diverse_plate_ppv(y_test, preds, clusters=clusters[test_idx].tolist())

            overall_res_ensemble["fit_time"].append(fit_time)
            overall_res_ensemble["pred_time"].append(pred_time)
            overall_res_ensemble["precision"].append(ppv)
            overall_res_ensemble["recall"].append(recall)
            overall_res_ensemble["balanced_accuracy"].append(ba)
            overall_res_ensemble["AUC_ROC"].append(auc_roc)
            overall_res_ensemble["AUC_PR"].append(auc_pr)
            overall_res_ensemble["PlatePPV"].append(p_ppv)
            overall_res_ensemble["DivPlatePPV"].append(dp_ppv)

            print("ensemble", overall_res_ensemble)
        return pd.DataFrame(overall_res_ensemble)


def train(data_path, out_pkl):
    """
    This function shows an example of how the original code can be used to train
    a GBT-Big model.

    Arguments:
    - data_path: path to parquet file with training data (mandatory columns:
        LABEL, FCFP6, ATOMPAIR; optional column: CLUSTER_ID)
    - out_pkl: path to output trained model pickle file

    Details:
    If CLUSTER_ID is present, in theory the "mates" of the ensemble should be
    stratified by cluster, but in practice the original code doesn't do that.
    So, as of now, CLUSTER_ID has NO effect.
    """
    columns = ["LABEL", "FCFP6", "ATOMPAIR"]
    schema = pl.read_parquet_schema(data_path)
    if "CLUSTER_ID" in schema:
        columns.append("CLUSTER_ID")
    df = pl.read_parquet(data_path, columns=columns)
    # Convert to a 2d array
    fcfp6 = np.stack(df["FCFP6"])
    bfcfp6 = (fcfp6 > 0).astype(np.int32)
    atompair = np.stack(df["ATOMPAIR"])
    train_data = {
        "2048-bFCFP6": bfcfp6,
        "2048-FCFP6": fcfp6,
        "Atom Pair FP": atompair,
    }
    binary_labels = df["LABEL"].to_numpy()
    if "CLUSTER_ID" in schema:
        clusters = df["CLUSTER_ID"].to_numpy()
    else:
        clusters = None

    m = Model()
    m.fit(
        train_data = train_data,
        binary_labels = binary_labels,
        clusters = clusters,
        ensemble = 5,
    )

    with open(out_pkl, "wb") as f:
        pickle.dump(m, f)


def train_valid(data_path, val_cluster):
    """
    Runs training and validation for the GBT-Big model. The model is tested on
    the specified val_cluster and trained on the others. Results are sent
    to wandb.

    Arguments:
    - data_path: path to pytorch dataset with training data (mandatory fields:
        LABEL, FCFP6, ATOMPAIR, CLUSTER_ID)
    - val_cluster: cluster ID to be held out for validation

    """
    # Get indices for training and validation based on CLUSTER_ID
    val_cluster = int(val_cluster)
    dataset = torch.load(data_path, weights_only=False)
    train_mask = dataset.CLUSTER_ID != val_cluster
    test_mask = dataset.CLUSTER_ID == val_cluster

    # Convert to a 2d array
    fcfp6 = np.stack(dataset.FCFP6[train_mask])
    bfcfp6 = (fcfp6 > 0).astype(np.int32)
    atompair = np.stack(dataset.ATOMPAIR[train_mask])
    train_data = {
        "2048-bFCFP6": bfcfp6,
        "2048-FCFP6": fcfp6,
        "Atom Pair FP": atompair,
    }
    binary_labels_train = np.array(dataset.y[train_mask], dtype=bool)

    m = Model()
    m.fit(
        train_data = train_data,
        binary_labels = binary_labels_train,
        clusters = None,
        ensemble = 5,
    )

    fcfp6 = np.stack(dataset.FCFP6[test_mask])
    bfcfp6 = (fcfp6 > 0).astype(np.int32)
    atompair = np.stack(dataset.ATOMPAIR[test_mask])
    test_data = [
        bfcfp6,
        fcfp6,
        atompair,
    ]
    y_test = np.array(dataset.y[test_mask], dtype=bool)

    preds = m.screen_fingerprints(test_data)[0]
    discrete_preds = (preds > 0.3).astype(int)

    # manual wandb
    wandb_run = wandb.init(entity = 'nonsense-mediated-decay', project='nonsense-mediated-decay', name = f"Wellnitz_cv_{val_cluster}")

    log_dict = {
        "ppv": precision_score(y_test, discrete_preds),
        "recall": recall_score(y_test, discrete_preds),
        "auc_roc": roc_auc_score(y_test, preds),
        "ba": balanced_accuracy_score(y_test, discrete_preds),
        "auc_pr": average_precision_score(y_test, preds),
        "p_ppv": plate_ppv(y_test, preds, top_n=128),
        # "dp_ppv": diverse_plate_ppv(y_test, preds, clusters=clusters[test_idx].tolist()),
    }
    log_dict["val_confusion_matrix"] = wandb.plot.confusion_matrix(
        y_true=y_test,
        preds=discrete_preds,
        class_names=["Negative", "Positive"]
    )
    log_dict["val_roc_curve"] = wandb.plot.roc_curve(
        y_test,
        np.vstack((1-preds, preds)).T, # Use the (N, 2) or (N,) array of probabilities
        labels=["Negative", "Positive"]
    )
    log_dict["val_pr_curve"] = wandb.plot.pr_curve(
        y_test,
        np.vstack((1-preds, preds)).T, # Use the (N, 2) or (N,) array of probabilities
        labels=["Negative", "Positive"]
    )

    wandb_run.log(log_dict)

    wandb_run.finish()


def predict(model_path, data_path, out_pkl):
    """
    Uses the GTB-Big pre-trained model to predict binding probabilities in a
    FP data set. Creates a new parquet file identical to the input data, except that
    it has a new column called WELLNITZ_2024_PRED containing the prediction.

    Arguments:
    - model_path: path to a pickle with the trained model (see https://github.com/jimmyjbling/SGC-DEL-ML-WDR91)
    - data_path: path to pq file with columns FCFP6 and ATOMPAIR
    - out_pq: path to output pq file
    """
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    data = pl.read_parquet(data_path, columns=["FCFP6", "ATOMPAIR"])

    fcfp6 = np.stack(data["FCFP6"])
    bfcfp6 = (fcfp6 > 0).astype(np.int32)
    atompair = np.stack(data["ATOMPAIR"])

    # Convert to a list of lists, making sure the order of the features is correct
    # We can check with model._fp_func and for GBT-Big the features are bFCFP6,
    # FCFP6, and Atom Pair FP, in this order.
    fps = [
        bfcfp6,
        fcfp6,
        atompair,
    ]

    train_pred = model.screen_fingerprints(fps)[0]
    with open(out_pkl, "wb") as f:
        pickle.dump(train_pred, f)


def validate(data_path, out_png, pred_column = "WELLNITZ_2024_PRED"):
    """
    Takes a parquet file with columns "LABEL" and "${pred_column}" and
    calculates performance metrics.

    Arguments:
    - data_path: path to a parquet with the training data and predicted labels
    - out_png: path to output png file with ROC curve and AUC
    """
    df = pl.read_parquet(data_path, columns=["LABEL", pred_column])
    pred = df[pred_column].to_numpy()
    label = df["LABEL"].to_numpy()

    fpr, tpr, _ = roc_curve(label, pred)
    auc_score = roc_auc_score(label, pred)
    ppv = plate_ppv(label, pred)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {auc_score:.2f}, PPV = {ppv}')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.savefig(out_png)


def main():
    parser = argparse.ArgumentParser(description='A script for training and predicting with models.')
    
    subparsers = parser.add_subparsers(dest='command', required=True, help='Command to execute')
    
    # Subparser for the "train" command
    train_parser = subparsers.add_parser('train', help='Train a model')
    train_parser.add_argument('--data', type=str, required=True, help='Path to the data file (parquet with columns FCFP6, ATOMPAIR, LABEL, and (optionally) CLUSTER_ID)')
    train_parser.add_argument('--out_pkl', type=str, required=True, help='Path to the output file containing the pickled trained model')
    
    # Subparser for the "train_valid" command
    train_valid_parser = subparsers.add_parser('train_valid', help='Train on (k-1) clusters and validate on kth cluster')
    train_valid_parser.add_argument('--data', type=str, required=True, help='Path to the data file (parquet with columns FCFP6, ATOMPAIR, LABEL, and CLUSTER_ID)')
    train_valid_parser.add_argument('--val_cluster', type=int, required=True, help='Cluster id used for validation')
    
    # Subparser for the "predict" command
    predict_parser = subparsers.add_parser('predict', help='Make predictions with a trained model')
    predict_parser.add_argument('--model', type=str, required=True, help='Path to the model file')
    predict_parser.add_argument('--data', type=str, required=True, help='Path to the data file (parquet with columns FCFP6 and ATOMPAIR)')
    predict_parser.add_argument('--out_pkl', type=str, required=True, help='Path to the output file (pickle with a np.array with the predicted scores for the given data)')
    
    # Subparser for the "validate" command
    validate_parser = subparsers.add_parser('validate', help='Validate a prediction')
    validate_parser.add_argument('--data', type=str, required=True, help='Path to a "predicted" data file')
    validate_parser.add_argument('--pred_column', type=str, required=True, help='Column name with the prediction')
    validate_parser.add_argument('--out_png', type=str, required=True, help='Path to output png file with ROC curve plot')

    # Parse the arguments
    args = parser.parse_args()
    
    if args.command == 'train':
        print("Training the model...")
        data_path = args.data
        out_pkl = args.out_pkl
        print(f"Training the GBT-Big model on data from {data_path}")
        train(data_path, out_pkl)
    elif args.command == 'train_valid':
        print("Training and validating the model...")
        data_path = args.data
        val_cluster = args.val_cluster
        train_valid(data_path, val_cluster)
        # Add your validation logic here
    elif args.command == 'predict':
        model_path = args.model
        data_path = args.data
        out_pkl = args.out_pkl
        print(f"Predicting with model from {model_path} on data from {data_path}")
        predict(model_path, data_path, out_pq)
    elif args.command == 'validate':
        print("Validating the model...")
        data_path = args.data
        out_png = args.out_png
        pred_column = args.pred_column
        validate(data_path, out_png, pred_column=pred_column)
        # Add your validation logic here
    else:
        print("Invalid command")
        sys.exit(1)


if __name__ == '__main__':
    main()
