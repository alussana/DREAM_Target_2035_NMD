#!/usr/bin/env nextflow

nextflow.enable.dsl=2

include { publish } from './modules/utils'
include { split } from './modules/utils'
include { concatenate } from './modules/utils'
include { read_wandb_key } from './modules/utils'

include { assign_clusters } from './modules/dataset'
include { viz_clusters } from './modules/dataset'


workflow STEP_1_TRAIN_DATASET {

    main:
        // TMP: for now we are using a locally stored dataset
        dataset_pq = Channel.fromPath("${step_1_train_pq}")

        dataset_clustered_pq = assign_clusters( dataset_pq )

        viz_clusters( dataset_clustered_pq )

    emit:
        dataset_clustered_pq

}


/*workflow STEP_1_TEST_DATASET {

    main:
        // TMP: currently we are using a locally stored dataset
        dataset_pq = Channel.fromPath("${step_1_test_pq}")

}*/


/*workflow STEP_1_TRAIN_MODEL_BASELINE {

    take:
        dataset_clustered_pq
        wandb_key

    main:
        partitions = Channel.from(0..${params.k_fold})
        cv_input_ch = partitions.combine(dataset_clustered_pq)
        run_crossval( cv_input_ch, wandb_key )

}*/


workflow STEP_1 {

    take:
        wandb_key

    main:
        train_dataset_clustered_pq = STEP_1_TRAIN_DATASET()

        // test_dataset_clustered_pq = STEP_1_TEST_DATASET()

        // model_baseline = STEP_1_TRAIN_MODEL_BASELINE( train_dataset_clustered_pq, wandb_key )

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