#!/usr/bin/env nextflow

nextflow.enable.dsl=2

include { publish; publish as pub_delvaeformer; publish as pub_hipredelformer; publish as pub_wellnitz } from './modules/utils'
include { split } from './modules/utils'
include { concatenate } from './modules/utils'

include { assign_inference_clusters } from './modules/dataset'
include { viz_inference_clusters } from './modules/dataset'
include { make_inference_deldataset } from './modules/dataset'
include { make_known_ligands_parquet } from './modules/dataset'
include { assign_to_existing_clusters } from './modules/dataset'
include { make_known_ligands_deldataset } from './modules/dataset'
include { assign_clusters } from './modules/dataset'
include { make_deldataset } from './modules/dataset'
include { fp_similarity } from './modules/dataset.nf'

include { predict_wellnitz_2024 } from './modules/model_runs'
include { inference_wellnitz_2024 } from './modules/model_runs'
include { inference_delvaeformer } from './modules/model_runs'
include { inference_hipredelformer } from './modules/model_runs'

include { sel_n_delvaeformer_step_1 } from './modules/sel_n'
include { sel_n_hipredelformer_step_2 } from './modules/sel_n'

include { smiles2sdf } from './modules/smiles_methods.nf'
include { gnina } from './modules/smiles_methods.nf'


// TMP: replicated from training.nf
workflow STEP_1_TRAIN_DATASET {

    main:
        // TMP: for now we are using locally stored data
        dataset_pq = Channel.fromPath("${step_1_train_pq}")

        // assign molecules to clusters based on molecular similarity
        clusters = assign_clusters( dataset_pq )

        // make Pytorch dataset
        dataset_pt = make_deldataset( clusters.map { it -> it[0] } )

    emit:
        clusters
        dataset_pt

}


// TMP: replicated from training.nf
workflow STEP_1_KNOWN_LIGANDS_DATASET {

    take:
        centroids

    main:
        // TMP: for now we are using locally stored data
        dataset_csv = Channel.fromPath("${step_1_known_ligands_csv}")

        dataset_pq = make_known_ligands_parquet( dataset_csv )

        // assign molecules to clusters based on molecular similarity
        clustered_pq = assign_to_existing_clusters( dataset_pq, centroids )

        // sample size (n=14) is too small for visualization so we omit it

        // make Pytorch dataset
        dataset_pt = make_known_ligands_deldataset( clustered_pq )

    emit:
        dataset_pt

}


workflow STEP_1_TEST_DATASET {

    main:
        // TMP: for now we are using locally stored data
        dataset_pq = Channel.fromPath("${step_1_test_pq}")

        // assign molecules to clusters based on molecular similarity
        clustered_pq = assign_inference_clusters( dataset_pq )

        // visualize the clusters assigned by assign_clusters()
        viz_inference_clusters( clustered_pq )

        // make Pytorch dataset
        dataset_pt = make_inference_deldataset( clustered_pq )

    emit:
        dataset_pt

}


workflow STEP_1_PREDICT_WELLNITZ_TEST_DATASET {

    main:
        // TMP: for now we are using a locally stored dataset
        dataset_pq = Channel.fromPath("${step_1_test_pq}")
        pretrained_model = Channel.fromPath("${wellnitz_gbt_big_model}")

        dataset_with_wellnitz_pred_pq = predict_wellnitz_2024( pretrained_model, dataset_pq )

    emit:
        dataset_with_wellnitz_pred_pq

}


workflow STEP_1_PREDICT {

    main:
        // prepare the test dataset
        dataset_pt = STEP_1_TEST_DATASET()

        // run inference of DELVAEFormer model
        predictions_delvaeformer = inference_delvaeformer( dataset_pt, 
                                                           "${out_dir}/${params.model_ckpt_suffix_delvaeformer}" )

        // publish the results
        pub_delvaeformer( predictions_delvaeformer, "inference/step_1/DELVAEFormer/inference_results.tsv" )

        // select top hits
        top_hits_delvaeformer = sel_n_delvaeformer_step_1( predictions_delvaeformer )

    emit:
        dataset_pt

}


workflow STEP_2 {

    main:
        // Create known-ligands datasets in various formats
        dataset_known_csv = Channel.fromPath("${step_1_known_ligands_csv}")
        dataset_known_pq = make_known_ligands_parquet( dataset_known_csv )
        dataset_known_smiles = dataset_known_csv
            .splitCsv(header: ["smiles", "ID"], skip: 1)
            .map { it -> it.smiles }
            .collectFile(newLine: true)
        dataset_known_sdf = smiles2sdf(dataset_known_smiles)

        // Run gnina on known ligands
        // gnina_known = gnina("${receptor_pdb}", dataset_sdf)

        // Run gnina on test compounds similar to known ligands
        dataset_test_pq = Channel.fromPath("${step_1_test_pq}")
        // fp_similarity returns a tsv with RandomID, max similarity, and which max
        // Then we need to join this with the parquet to extract the smiles
        // Thenwe convert the smiles to sdf
        fp_similarity(dataset_known_pq, dataset_test_pq, params.mol_fp_for_distance)

        // Run gnina on top model predictions
        // predictions_delvaeformer = Channel.fromPath("inference/step_1/DELVAEFormer/inference_results.tsv")

}


workflow STEP_2_KNOWN_LIGANDS_DATASET {

    take:
        centroids

    main:
        // TMP: for now we are using locally stored data
        dataset_csv = Channel.fromPath("${step_1_known_ligands_csv}")

        dataset_pq = make_known_ligands_parquet( dataset_csv )

        // assign molecules to clusters based on molecular similarity
        clustered_pq = assign_to_existing_clusters( dataset_pq, centroids )

        // sample size (n=14) is too small for visualization so we omit it

        // make Pytorch dataset
        dataset_pt = make_known_ligands_deldataset( clustered_pq )

    emit:
        dataset_pt

}


workflow STEP_2_KNOWN_LIGANDS_INFERENCE {

    take:
        dataset_pt
        delvaeformer
        hipredelformer

    main:
        // run inference of DELVAEFormer model
        predictions_delvaeformer = inference_delvaeformer( dataset_pt, delvaeformer )

        // run inference of HiPreDELFormer model
        predictions_hipredelformer = inference_hipredelformer( dataset_pt, hipredelformer )

        // publish the results
        pub_delvaeformer( predictions_delvaeformer, "inference/known_ligands/DELVAEFormer/inference_results.tsv" )
        pub_hipredelformer( predictions_hipredelformer, "inference/known_ligands/HiPreDELFormer/inference_results.tsv" )

    emit:
        predictions_delvaeformer
        predictions_hipredelformer

}


workflow STEP_2_PREDICT {

    take:
        dataset_pt

    main:
        // TMP: replicated from training.nf
        train_dataset = STEP_1_TRAIN_DATASET()
        known_ligands_dataset = STEP_1_KNOWN_LIGANDS_DATASET( train_dataset.clusters.map { it -> it[1] } )

        // run inference on known binders with available models
        known_ligands_predictions = STEP_2_KNOWN_LIGANDS_INFERENCE( known_ligands_dataset.dataset_pt,
                                                                    "${out_dir}/${params.model_ckpt_suffix_delvaeformer}",
                                                                    "${out_dir}/${params.model_ckpt_suffix_hipredelformer}" )

        // run inference on test dataset with HiPreDELFormer model
        predictions_hipredelformer = inference_hipredelformer( dataset_pt, 
                                                               "${out_dir}/${params.model_ckpt_suffix_hipredelformer}" )
        
        // publish the results 
        pub_hipredelformer( predictions_hipredelformer, "inference/step_2/HiPreDELFormer/inference_results.tsv" )

        // select top hits
        top_hits_hipredelformer = sel_n_hipredelformer_step_2( predictions_hipredelformer )

}


workflow PUBLISH_CONFIG {

    main:
        config_ch = Channel.fromPath("${projectDir}/nextflow.config")
        val_ch = Channel.of('workflow/nextflow.config')
        
        publish( config_ch, val_ch )

}


workflow {

    //STEP_1_PREDICT_WELLNITZ_TEST_DATASET()  TMP: not ran on Codon HPC

    step_1_out = STEP_1_PREDICT()

    //STEP_2()  TMP: not ran on Codon HPC

    STEP_2_PREDICT( step_1_out.dataset_pt )

    PUBLISH_CONFIG()

}
