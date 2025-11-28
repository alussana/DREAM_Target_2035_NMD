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
include { extract_top_smiles as extract_top_smiles_known_ligands } from './modules/dataset.nf'
include { extract_top_smiles as extract_top_smiles_prediction } from './modules/dataset.nf'
include { extract_all_smiles } from './modules/smiles_methods.nf'

include { predict_wellnitz_2024 } from './modules/model_runs'
include { inference_wellnitz_2024 } from './modules/model_runs'
include { inference_delvaeformer } from './modules/model_runs'
include { inference_hipredelformer } from './modules/model_runs'

include { sel_n_delvaeformer_step_1 } from './modules/sel_n'
include { sel_n_hipredelformer_step_2 } from './modules/sel_n'
include { sel_n_del_gnina_step_2 } from './modules/sel_n'

include { smiles2sdf as smiles2sdf_known } from './modules/smiles_methods.nf'
include { smiles2sdf as smiles2sdf_test } from './modules/smiles_methods.nf'
include { run_gnina as run_gnina_known } from './modules/smiles_methods.nf'
include { run_gnina as run_gnina_test } from './modules/smiles_methods.nf'
include { combine_gnina_results } from './modules/smiles_methods.nf'
include { integrate_gnina_with_pred } from './modules/smiles_methods.nf'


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
/*
        // Create known-ligands datasets in various formats
        dataset_known_csv = Channel.fromPath("${step_1_known_ligands_csv}")
        dataset_known_pq = make_known_ligands_parquet( dataset_known_csv )
        dataset_known_smiles = dataset_known_csv
            .splitCsv( header: ["smiles", "ID"], skip: 1 )
            .map { it -> it.smiles }
            .collectFile( newLine: true )
        dataset_known_sdf = smiles2sdf_known(dataset_known_smiles)

        // Run gnina on known ligands
        gnina_known = run_gnina_known("${receptor_pdb}", dataset_known_sdf)

        // Run gnina on test compounds similar to known ligands
        dataset_test_pq = Channel.fromPath("${step_2_test_pq}")
        // Then we need to join this with the parquet to extract the smiles
        // Thenwe convert the smiles to sdf
        fp_similarity(dataset_known_pq, dataset_test_pq, params.mol_fp_for_distance)
        top_smiles_known_ligands = extract_top_smiles_known_ligands(fp_similarity.out, "max_similarity", 10, dataset_test_pq)

        // Run gnina on top model predictions
        predictions_delformer = Channel.fromPath("inference/step_1/DELFOMER/inference_results.tsv")
        top_smiles_prediction = extract_top_smiles_prediction(predictions_delformer, "Prediction", 20, dataset_test_pq)

        top_smiles_known_ligands.concat(top_smiles_prediction)
            .collectFile( keepHeader: true, skip: 1)
            .splitText( keepHeader: true )
            .unique()
            .collectFile()
            .set {all_top_smiles}

        all_top_sdf = smiles2sdf_test(all_top_smiles)
        gnina_top = run_gnina_test("${receptor_pdb}", all_top_sdf)

*/
        receptor = Channel.fromPath("${receptor_pdb}")
        dataset_test_pq = Channel.fromPath("${step_2_test_pq}")
        predictions_delformer = Channel.fromPath("inference/step_1/DELFOMER/inference_results.tsv")
        // Run gnina on all compounds
        all_smiles_sorted = extract_all_smiles(predictions_delformer, "Prediction", dataset_test_pq)
            .splitText(by: 256, file: true)
            .map { it -> [it.name, it] }

        all_smiles_sdf = smiles2sdf_test(all_smiles_sorted)
        gnina_all = run_gnina_test(receptor.combine(all_smiles_sdf))

}

workflow STEP_2_COMBINE_GNINA {
    main:
        gnina_all = channel.fromPath("dataset/gnina/smiles.*.txt.{results.sdf.gz,input.sdf,input.smiles}")
            .map { it -> [(it =~ /^(.*?\.txt)/)[0][1], it] }
            .groupTuple(sort: true)
            .map { it -> [it[1][2], it[1][0], it[1][1]] }
        gnina_combined = combine_gnina_results(gnina_all).collectFile()

        pred = Channel.fromPath("dataset/step_2/inference/HiPreDELFormer_inference_results.tsv")

        gnina_pred = integrate_gnina_with_pred(gnina_combined, "${step_2_test_pq}", pred)

        sel_n_del_gnina_step_2(gnina_pred)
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
