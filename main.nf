#!/usr/bin/env nextflow

nextflow.enable.dsl=2

include { publish; publish as pub_delvaeformer } from './modules/utils'
include { split } from './modules/utils'
include { concatenate } from './modules/utils'
include { read_wandb_key } from './modules/utils'

include { assign_clusters } from './modules/dataset'
include { viz_clusters } from './modules/dataset'
include { make_deldataset } from './modules/dataset'
include { assign_inference_clusters } from './modules/dataset'
include { viz_inference_clusters } from './modules/dataset'
include { make_inference_deldataset } from './modules/dataset'
include { train_wellnitz_2024 } from './modules/dataset'
include { predict_wellnitz_2024 } from './modules/dataset'
include { validate_wellnitz_2024 } from './modules/dataset'

include { train_valid_delvaeformer } from './modules/model_runs'
include { train_valid_delvae } from './modules/model_runs'
include { train_valid_delvaefp } from './modules/model_runs'
include { train_valid_delformer } from './modules/model_runs'
include { fit_delvaeformer } from './modules/model_runs'
include { fit_delvae } from './modules/model_runs'
include { fit_delvaefp } from './modules/model_runs'
include { fit_delformer } from './modules/model_runs'
include { inference_delvaeformer } from './modules/model_runs'
include { inference_delvae } from './modules/model_runs'
include { inference_delvaefp } from './modules/model_runs'
include { inference_delformer } from './modules/model_runs'

workflow STEP_1_TRAIN_DATASET {

    main:
        // TMP: for now we are using locally stored data
        dataset_pq = Channel.fromPath("${step_1_train_pq}")

        // assign molecules to clusters based on molecular similarity
        clustered_pq = assign_clusters( dataset_pq )

        // visualize the clusters assigned by assign_clusters()
        viz_clusters( clustered_pq )

        // make Pytorch dataset
        dataset_pt = make_deldataset( clustered_pq )

    emit:
        clustered_pq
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
        train_valid_delvaeformer = train_valid_delvaeformer( cv_input_ch, wandb_key )

        // run cross validation of DELVAE model
        //train_valid_delvae( cv_input_ch, wandb_key )

        // run cross validation of DELVAEFP model
        //train_valid_delvaefp( cv_input_ch, wandb_key )

        // run cross validation of DELFORMER model
        //train_valid_delformer( cv_input_ch, wandb_key )

}


workflow STEP_1_FULL_TRAINING {

    take:
        dataset_pt
        wandb_key

    main:
        // run full training of DELVAEFormer model
        delvaeformer = fit_delvaeformer( dataset_pt, wandb_key )
        
        // run full training of DELVAE model
        //delvae = fit_delvae( dataset_pt, wandb_key )

        // run full training of DELVAEFP model
        //delvaefp = fit_delvaefp( dataset_pt, wandb_key )

        // run full training of DELFORMER model
        //delformer = fit_delformer( dataset_pt, wandb_key )

    emit:
        delvaeformer
        //delvae
        //delvaefp
        //delformer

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


workflow STEP_1_INFERENCE {

    take:
        dataset_pt
        delvaeformer
        //delvae
        //delvaefp
        //delformer

    main:
        // run inference of DELVAEFormer model
        predictions_delvaeformer = inference_delvaeformer( dataset_pt, delvaeformer )

        // run inference of DELVAE model
        //predictions_delvae = inference_delvae( dataset_pt, delvae )

        // run inference of DELVAEFP model
        //predictions_delvaefp = inference_delvaefp( dataset_pt, delvaefp )

        // run inference of DELFORMER model
        //predictions_delformer = inference_delformer( dataset_pt, delformer )

        // publish the results
        pub_delvaeformer( predictions_delvaeformer, "inference/step_1/DELVAEFormer/inference_results.tsv" )
        //pub_delvae( predictions_delvae, "inference/step_1/DELVAE/inference_results.tsv" )
        //pub_delvaefp( predictions_delvaefp, "inference/step_1/DELVAEFP/inference_results.tsv" )
        //pub_delformer( predictions_delformer, "inference/step_1/DELFOMER/inference_results.tsv" )

    emit:
        predictions_delvaeformer
        //predictions_delvae
        //predictions_delvaefp
        //predictions_delformer

}


/*workflow STEP_1_PREDICT {

    // TMP: because of weird Nextflow issues we run inference in a separate,
    //      intependent workflow; see STEP_1_INFERENCE() for the better way

    main:
        // prepare the test dataset
        dataset_pt = STEP_1_TEST_DATASET()

        // run inference of DELVAE model
        //predictions_delvae = inference_delvae( dataset_pt, "${out_dir}/${params.model_ckpt_suffix_delvae}" )

        // publish the results
        //publish( predictions_delvae, "inference/step_1/DELVAE/inference_results.tsv" )

}*/


workflow STEP_1_WELLNITZ_TRAIN_DATASET {

    main:
        train_dataset = STEP_1_TRAIN_DATASET()

        wellnitz_model = train_wellnitz_2024(train_dataset.clustered_pq)

    emit:
        wellnitz_model
}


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


workflow STEP_1_PREDICT_WELLNITZ_TEST_DATASET {

    main:
        // TMP: for now we are using a locally stored dataset
        dataset_pq = Channel.fromPath("${step_1_test_pq}")
        pretrained_model = Channel.fromPath("${wellnitz_gbt_big_model}")

        dataset_with_wellnitz_pred_pq = predict_wellnitz_2024( pretrained_model, dataset_pq )

    emit:
        dataset_with_wellnitz_pred_pq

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
        models = STEP_1_FULL_TRAINING( train_dataset.dataset_pt, wandb_key )

        // TMP: because of weird Nextflow issues we run inference as a separate
        //      intependent workflow; see STEP_1_PREDICT()
        
        // prepare the test dataset
        test_dataset = STEP_1_TEST_DATASET()
        
        // perform inference on the test dataset with available models
        predictions = STEP_1_INFERENCE( test_dataset.dataset_pt,
                                        models.delvaeformer )

}


workflow PUBLISH_CONFIG {

    main:
        config_ch = Channel.fromPath("${projectDir}/nextflow.config")
        val_ch = Channel.of('workflow/nextflow.config')
        
        publish( config_ch, val_ch )

}


workflow {

    wandb_key = read_wandb_key()

    STEP_1( wandb_key )

    // TMP: because of weird Nextflow issues we run inference separately with
    //      the already fitted models. When you uncomment the line below, you 
    //      need to comment the line above (STEP_1). Yes. I know. Shut up.
    //STEP_1_PREDICT()

    PUBLISH_CONFIG()

}
