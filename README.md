# DREAM Target 2035 Challenge - Nonsense-mediated Decay Team

## Build the container image

Requires [Docker](https://www.docker.com) and [Apptainer](https://apptainer.org).

```bash
docker build -t dream_target_2035_nmd - < env/Dockerfile
docker save -o env/dream_target_2035_nmd.tar.gz dream_target_2035_nmd
singularity build env/dream_target_2035_nmd.sif docker-archive://env/dream_target_2035_nmd.tar.gz
```

## WandB key

Save [your WandB key](https://wandb.ai/authorize) in `wandb.key`. The workflow will look for this file to automatically save the logs and the artifacts that will be generated during the training of the models:

```bash
echo "<YOUR_WANB_API_KEY>" > wandb.key
```

## Customise `nextflow.config`

Modify `process.executor`, `process.queue`, `workDir`, and `env.out_dir` according to the infrastructure where the workflow will be executed. Find the Nextflow [configuration file](https://www.nextflow.io/docs/latest/config.html) documentation.

Set `params.torch_cache_dir` according to your preference.

Alternatively, as a minimal example to run the workflow locally, just replace the `nextflow.config` with `misc/nextflow-local.config` (a backup `nextflow.config~` will be created):

```bash
mv misc/nextflow-local.config nextflow.config -b
```

## Dataset


### Challenge step 1

Data for model training and for inference need to be added manually at the locations specified in `${env.step_1_train_pq}` and `${env.step_1_test_pq}`. These files can be downloaded from [Aircheck](https://aircheck.ai/datasets) and [Synapse](https://www.synapse.org/Synapse:syn66351346), respectively.


### Challenge step 2

Training data is the same as step 1. Test data should be download from [Synapse](https://www.synapse.org/Synapse:syn66736802) and saved at `${env.step_2_test_pq}`

## Run the workflow

Build the models:

```bash
nextflow run training.nf -resume -c nextflow.config -with-dag misc/flowchart_training.svg
```

![flowchart](misc/flowchart_training.svg)

Perform inference and hit selection:

```bash
nextflow run inference.nf -resume -c nextflow.config -with-dag misc/flowchart_inference.svg
```

![flowchart](misc/flowchart_inference.svg)


## Results

The submission files for the steps 1 and 2 of the Challenge are generated at:

```bash
${out_dir}/inference/step_<STEP_N>/sel_n/<MODEL_NAME>/TeamNonsenseMediatedDecay.csv
```