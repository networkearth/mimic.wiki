## Components

The best way to learn about the components of `mimic` is to look at the code. However, here's a brief overview:

1. `mimic-log-odds-compute` - the compute environment where batch jobs are run.
2. `mimic-log-odds-job-queue` - the job queue where batch jobs are submitted.
3. `mimic-log-odds-vpc` - the vpc where the compute environment is run.
4. `mimic-log-odds-execution-role` - the execution role used by the batch jobs and lambdas.
5. `mimic-log-odds-lambda`: the s3 bucket where the lambda code is stored.
6. `mimic-log-odds-models`: the s3 bucket where the models are stored.
7. `mimic-log-odds-tfrecords`: the s3 bucket where the tfrecords are stored.
8. `mimic-log-odds-build-tfrecords`: the batch job that builds a partition's worth of tfrecords.
9. `mimic-log-odds-run-train-model`: the batch job that trains a single model.
10. `mimic-log-odds-batch-infer-partition`: the batch job that makes inferences on a partition's worth of dataset.
11. `mimic-log-odds-build-tfrecords`: the lambda that kicks off the build tfrecords jobs for all the partitions.
12. `mimic-log-odds-run-experiment`: the lambda that kicks off the run train model jobs for all the models.
13. `mimic-log-odds-batch-infer`: the lambda that kicks off the batch infer partition jobs for all the partitions.

## Deploying `mimic-log-odds`

Thanks to `watercycle` it's as easy as navigating to each component directory and running:

```bash
watercycle deploy <deployment>
```