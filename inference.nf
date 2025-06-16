#!/usr/bin/env nextflow

nextflow.enable.dsl=2

include { publish; publish as pub_delvaeformer } from './modules/utils'
include { split } from './modules/utils'
include { concatenate } from './modules/utils'

include { assign_inference_clusters } from './modules/dataset'
include { viz_inference_clusters } from './modules/dataset'
include { make_inference_deldataset } from './modules/dataset'

include { inference_delvaeformer } from './modules/model_runs'

include { sel_n_v1 } from './modules/sel_n'

include { smiles2sdf } from './modules/smiles_methods.nf'
include { gnina } from './modules/smiles_methods.nf'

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
        top_hits_v1 = sel_n_v1( predictions_delvaeformer )
        
}


workflow STEP_2 {

    main:
        dataset_smiles = Channel.fromPath("${step_1_known_ligands_csv}")
            .splitCsv(header: ["smiles", "ID"], skip: 1)
            .map { it -> it.smiles }
            .collectFile(newLine: true)

        dataset_sdf = smiles2sdf(dataset_smiles)

        gnina_known_ligands = gnina("${receptor_pdb}", dataset_sdf)

}


workflow PUBLISH_CONFIG {

    main:
        config_ch = Channel.fromPath("${projectDir}/nextflow.config")
        val_ch = Channel.of('workflow/nextflow.config')
        
        publish( config_ch, val_ch )

}


workflow {

    STEP_1_PREDICT_WELLNITZ_TEST_DATASET()

    STEP_1_PREDICT()

    PUBLISH_CONFIG()

}
