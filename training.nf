#!/usr/bin/env nextflow

nextflow.enable.dsl=2

include { publish; publish as pub_delvaeformer; publish as publish_hipredelformer; publish as pub_wellnitz } from './modules/utils'
include { split } from './modules/utils'
include { concatenate } from './modules/utils'
include { read_wandb_key } from './modules/utils'

include { assign_clusters } from './modules/dataset'
include { viz_clusters } from './modules/dataset'
include { make_deldataset } from './modules/dataset'
include { assign_inference_clusters } from './modules/dataset'
include { viz_inference_clusters } from './modules/dataset'
include { make_inference_deldataset } from './modules/dataset'
include { make_known_ligands_parquet } from './modules/dataset'
include { assign_to_existing_clusters } from './modules/dataset'
include { make_known_ligands_deldataset } from './modules/dataset'
include { make_strat_deldataset } from './modules/dataset'

include { train_valid_delvaeformer } from './modules/model_runs'
include { train_valid_hipredelformer } from './modules/model_runs'
include { train_valid_wellnitz_2024 } from './modules/model_runs'
include { train_valid_clara } from './modules/model_runs'
include { strat_train_valid_delvaeformer } from './modules/model_runs'
include { strat_train_valid_hipredelformer } from './modules/model_runs'
include { fit_delvaeformer } from './modules/model_runs'
include { fit_hipredelformer } from './modules/model_runs'
include { fit_wellnitz_2024 } from './modules/model_runs'
include { inference_delvaeformer } from './modules/model_runs'
include { inference_hipredelformer } from './modules/model_runs'
include { inference_wellnitz_2024 } from './modules/model_runs'
include { predict_wellnitz_2024 } from './modules/model_runs'
include { validate_wellnitz_2024 } from './modules/model_runs'


workflow STEP_1_TRAIN_DATASET {

    main:
        // TMP: for now we are using locally stored data
        dataset_pq = Channel.fromPath("${step_1_train_pq}")

        // assign molecules to clusters based on molecular similarity
        clusters = assign_clusters( dataset_pq )

        // visualize the clusters assigned by assign_clusters()
        viz_clusters( clusters.map { it -> it[0] } )

        // make Pytorch dataset
        dataset_pt = make_deldataset( clusters.map { it -> it[0] } )

    emit:
        clusters
        dataset_pt

}


workflow STEP_1_CV {

    take:
        dataset_pt
        wandb_key

    main:
        // list of cross validation folds: 1 to k
        partitions = Channel.from(0..params.k_fold-1)

        // combine the Pytorch Dataset with the fold id
        cv_input_ch = partitions.combine(dataset_pt)

        // run cross validation of DELVAEFormer model
        //train_valid_delvaeformer = train_valid_delvaeformer( cv_input_ch, wandb_key )

        // run cross validation of Wellnitz model
        //train_valid_wellnitz_2024( cv_input_ch, wandb_key )  TMP: error on Codon HPC

        // run cross validation on CLaRA model
        train_valid_clara = train_valid_clara( cv_input_ch, wandb_key )

}


workflow STEP_2_CV {

    take:
        clusters
        dataset_pt
        wandb_key

    main:
        // make DELDataset for stratified K-Fold cross validation
        strat_dataset_pt = make_strat_deldataset( clusters.map { it -> it[0] } )

        // list of cross validation folds: 1 to k
        partitions = Channel.from(0..params.k_fold-1)

        // combine the Pytorch Dataset with the fold id
        cv_input_ch = partitions.combine(dataset_pt)

        // run cross validation of HiPreDELFormer model
        train_valid_hipredelformer = train_valid_hipredelformer( cv_input_ch, wandb_key )

        // run stratified cross validation of HiPreDELFormer model
        strat_train_valid_hipredelformer = strat_train_valid_hipredelformer( partitions.combine(strat_dataset_pt), wandb_key ) 

        // run stratified cross validation of DELVAEFormer model
        strat_train_valid_delvaeformer = strat_train_valid_delvaeformer( partitions.combine(strat_dataset_pt), wandb_key )

}


workflow STEP_1_FULL_TRAINING {

    take:
        dataset_pt
        wandb_key

    main:
        // run full training of DELVAEFormer model
        delvaeformer = fit_delvaeformer( dataset_pt, wandb_key )

        // run full training of Wellnitz model
        wellnitz = fit_wellnitz_2024( dataset_pt, wandb_key )

    emit:
        delvaeformer
        wellnitz

}


workflow STEP_2_FULL_TRAINING {

    take:
        dataset_pt
        wandb_key

    main:
        // run full training of HiPreDELFormer model
        hipredelformer = fit_hipredelformer( dataset_pt, wandb_key )

    emit:
        hipredelformer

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


// not used in training.nf
/*workflow STEP_1_INFERENCE {

    take:
        dataset_pt
        delvaeformer
        wellnitz

    main:
        // run inference of DELVAEFormer model
        predictions_delvaeformer = inference_delvaeformer( dataset_pt, delvaeformer )

        // run inference of Wellnitz model
        predictions_wellnitz = inference_wellnitz_2024( dataset_pt, wellnitz )

        // publish the results
        pub_delvaeformer( predictions_delvaeformer, "inference/step_1/DELVAEFormer/inference_results.tsv" )
        pub_wellnitz( predictions_wellnitz, "inference/step_1/Wellnitz_2024/inference_results.tsv" )

    emit:
        predictions_delvaeformer
        predictions_wellnitz

}*/


// not used in training.nf
/*workflow STEP_2_INFERENCE {

    take:
        dataset_pt
        hipredelformer

    main:
        // run inference of HiPreDELFormer model
        predictions_hipredelformer = inference_hipredelformer( dataset_pt, hipredelformer )

        // publish the results
        publish_hipredelformer( predictions_hipredelformer, "inference/step_2/HiPreDELFormer/inference_results.tsv" )

    emit:
        predictions_hipredelformer

}*/


workflow STEP_1_PREDICT_WELLNITZ_TRAIN_DATASET {

    main:
        // TMP: for now we are using a locally stored dataset
        dataset_pq = Channel.fromPath("${step_1_train_pq}")
        pretrained_model = Channel.fromPath("${wellnitz_gbt_big_model}")

        dataset_with_wellnitz_pred_pq = predict_wellnitz_2024( pretrained_model, dataset_pq )
        dataset_with_wellnitz_pred_png = validate_wellnitz_2024( dataset_with_wellnitz_pred_pq )

    emit:
        dataset_with_wellnitz_pred_pq

}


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


workflow STEP_1_KNOWN_LIGANDS_INFERENCE {

    take:
        dataset_pt
        delvaeformer
        wellnitz

    main:
        // run inference of DELVAEFormer model
        // TMP: skipped on Codon HPC, done in inference.nf
        // predictions_delvaeformer = inference_delvaeformer( dataset_pt, delvaeformer )

        // run inference of Wellnitz model
        predictions_wellnitz = inference_wellnitz_2024( dataset_pt, wellnitz )

        // publish the results
        // TMP: skipped on Codon HPC, done in inference.nf
        //pub_delvaeformer( predictions_delvaeformer, "inference/known_ligands/DELVAEFormer/inference_results.tsv" )
        pub_wellnitz( predictions_wellnitz, "inference/known_ligands/Wellnitz_2024/inference_results.tsv" )

    emit:
        // TMP: skipped on Codon HPC, done in inference.nf
        //predictions_delvaeformer
        predictions_wellnitz

}


workflow STEP_1 {

    take:
        wandb_key

    main:
        // prepare the training dataset
        train_dataset = STEP_1_TRAIN_DATASET()

        // perform cross validation on the training dataset with available models
        STEP_1_CV( train_dataset.dataset_pt, wandb_key )

        // perform full training on the training dataset with available models
        //models = STEP_1_FULL_TRAINING( train_dataset.dataset_pt, wandb_key )

        // TMP: because of weird Nextflow issues we run inference as a separate
        //      intependent workflow; see inference.nf
        //
        // prepare the test dataset
        //test_dataset = STEP_1_TEST_DATASET()
        //
        // perform inference on the test dataset with available models
        //predictions = STEP_1_INFERENCE( test_dataset.dataset_pt,
        //                                models.delvaeformer )

        /*known_ligands_dataset = STEP_1_KNOWN_LIGANDS_DATASET( train_dataset.clusters.map { it -> it[1] } )

        known_ligands_predictions = STEP_1_KNOWN_LIGANDS_INFERENCE( known_ligands_dataset.dataset_pt,
                                                                    models.delvaeformer,
                                                                    models.wellnitz )

        train_dataset_pt = train_dataset.dataset_pt
        clusters = train_dataset.clusters

    emit:
        train_dataset_pt
        clusters*/

}


workflow STEP_2 {

    take:
        clusters
        train_dataset_pt
        wandb_key

    main:
        // perform cross validation on the training dataset with available models
        STEP_2_CV( clusters, train_dataset_pt, wandb_key )

        // perform full training on the training dataset with available models
        models = STEP_2_FULL_TRAINING( train_dataset_pt, wandb_key )

        // TMP: because of weird Nextflow issues we run inference as a separate
        //      intependent workflow; see inference.nf
        //
        // prepare the test dataset
        //test_dataset = STEP_1_TEST_DATASET()
        //
        // perform inference on the test dataset with available models
        //predictions = STEP_2_INFERENCE( test_dataset.dataset_pt, models.hipredelformer )

}


workflow PUBLISH_CONFIG {

    main:
        config_ch = Channel.fromPath("${projectDir}/nextflow.config")
        val_ch = Channel.of('workflow/nextflow.config')
        
        publish( config_ch, val_ch )

}


workflow {

    wandb_key = read_wandb_key()

    step_1_out = STEP_1( wandb_key )

    /*step_2_out = STEP_2( step_1_out.clusters,
                         step_1_out.train_dataset_pt,
                         wandb_key )*/

    PUBLISH_CONFIG()

}
