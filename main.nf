#!/usr/bin/env nextflow

nextflow.enable.dsl=2

include { publish } from './modules/utils'
include { split } from './modules/utils'
include { concatenate } from './modules/utils'
include { read_wandb_key } from './modules/utils'

include { assign_clusters } from './modules/dataset'
include { viz_clusters } from './modules/dataset'
include { make_deldataset } from './modules/dataset'

include { train_valid_dalvae } from './modules/model_runs'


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
        dataset_pq
        dataset_pt

}


workflow STEP_1_CV {

    take:
        dataset_pt
        wandb_key

    main:
        // list of cross validation folds: 1 to k
        partitions = Channel.from(0..params.k_fold)

        // combine the Pytorch Dataset with the fold id
        cv_input_ch = partitions.combine(dataset_pt)

        // run cross validation of DELVAE model
        train_valid_dalvae( cv_input_ch, wandb_key )

        // run cross validation of DELVA model
        //train_valid_cv_delva( cv_input_ch, wandb_key )


}


/*workflow STEP_1_TEST_DATASET {

    main:
        // TMP: currently we are using a locally stored dataset
        dataset_pq = Channel.fromPath("${step_1_test_pq}")

}*/


workflow STEP_1 {

    take:
        wandb_key

    main:
        train_dataset = STEP_1_TRAIN_DATASET()

        STEP_1_CV( train_dataset.dataset_pt, wandb_key )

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

    PUBLISH_CONFIG()

}