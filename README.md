# Hierarchical Image Classification of Insects and Plants for Biodiversity Monitoring in Agricultural Fields
Hierarchical classification refers to predicting multiple labels along a taxonomic hierarchy instead of a single label. Large-scale biodiversity monitoring for an agricultural setting involves classification of insects and plants, which is made feasible with the advancements in deep learning for image recognition. We aim to investigate how incorporating hierarchical information affects prediction accuracy across taxonomic ranks.

A fundamental challenge in deep learning is to have the right data. Many previous studies have explored image recognition for weed control and targeted pesticide use, thus lacking a focus on pollinators and natural enemies of pests. A dataset with large species diversity is needed, but it is not feasible to cover all known insect and plant species. 

 We curate two datasets, one for insects and one for plants, with images of selected agriculturally relevant species for biodiversity monitoring. We retrieve the images, which are annotated with labels along the taxonomic hierarchy, from the general database Global Biodiversity Information Facility (GBIF). We evaluate the dataset on three different architectures, incorporating hierarchical information to varying degrees. We achieve best performance with the model that relies on hierarchical information the most, with a species accuracy of 96.1\% for insects and 97.7\% for plants. We investigate the cases that challenge our models, finding that they often confuse species that have such a high morphological similarity that the necessary information to distinguish between the species is not available, either due to poor image resolution, viewpoint, or because the information is  non-visual, such as internal morphology.

## Setup
The external computing server we use is named hendrix. The hendrix scripts use Python 3.10.18. Dependencies are listed in requirements.txt. Hendrix-specific dependencies are included in requirements_hendrix.txt.

## GBIF dataset creation

Below is an overview of steps required to create the datasets

### Get the occurrence file

1. Initial species are found in scientific names files:

   ```text
   data/scientific_names/{insects,plants}.txt
   ```
2. To get extended list of species, run:

   ```text
   src/dataset_creation/scripts/data_fetch/gbif_occurrence_download.py
   ```

3. Run first filtering, which filters by EUROPE and requires at least 100 samples:

   ```text
   src/dataset_creation/scripts/data_filtering/gbif_first_filtering.py
   ```

4. Run agrosus and biotic to get relevant list of species
   
   ```text
   src/dataset_creation/scripts/data_filtering/agrosus.py
   src/dataset_creation/scripts/data_filtering/biotic.py
   ```

5. Run second filtering, using the output from 4, to filter by relevant species
   
   ```text
   src/dataset_creation/scripts/data_filtering/gbif_second_filtering.py
   ```

### Get images

1. Run downloadImages script. This requires occurrences.csv and multimedia.txt output from occurrence download.  

   ```text
   hendrix/downloadImages.sh
   ```


### Split dataset

1. Prepare data to get prepared_data.csv with image paths and gbif ids (hierarchy path is the occurrence file):
   
   ```text
   src/dataset_creation/scripts/data_processing/gbif_prepare.py
   ```

2. Split data to get csv with updated paths
   
   ```text
   src/dataset_creation/scripts/data_processing/data_split.py
   ```

3. Move images physically to split folders
   
   ```text
   src/dataset_creation/scripts/data_processing/move_images.py
   ```

## Training and evaluating the models
For Vanilla single, run:

```text
hendrix/vanilla_single_runner.sh
```

For Vanilla single*, run:

```text
hendrix/vanilla_single_runner_small.sh
```

For Simple hierarchical, run:

```text
hendrix/simple_hierarchical_runner.sh
```

For Consistency-aware, run:

```text
hendrix/ca_runner.sh
```

The following flags are passed to the Python runners. The Hendrix scripts above set
them inside the script, so edit the script to change their values. The listed
scripts currently use `--skip-training` and therefore require a checkpoint.

| Flag | Values / default | Purpose |
| --- | --- | --- |
| `--environment` | `local` or `hendrix` (required) | Select the data paths and environment. |
| `--domain` | `plants` or `insects` (required) | Select the dataset domain. |
| `--model` | `vanilla`, `vanilla_small`, or `spicy` (required for the vanilla runner) | Select Vanilla single, Vanilla single*, or Simple hierarchical. The CA runner selects its model automatically. |
| `--run-id` | Text (required) | Identify the run and its checkpoints and results. |
| `--epochs` | Integer; default `100` | Set the maximum number of training epochs. |
| `--num_workers` | Integer; default `4` | Set the number of data-loading workers. |
| `--skip-training` | No value; off by default | Skip training and load a checkpoint for evaluation. |
| `--resume_epoch` | Integer; default unset | Resume training from a checkpoint at this epoch. |
| `--evaluate_at_epoch` | Integer; default unset | Select a checkpoint epoch when skipping training. |
| `--early-stopping-metric` | `loss` or `hier_macro_f1`; default `loss` | Select the validation metric for early stopping and checkpoint selection. |
| `--test` | No value; off by default | Evaluate on the configured test datasets. |
| `--analyze` | No value; off by default | Generate prediction analysis for validation and any loaded test datasets. |
| `--alpha-de` | Number; default `0.5` | Set the CA direct-evaluation loss weight. |
| `--beta-in` | Number; default `0.5` | Set the CA induced-consistency loss weight. |
| `--disable-test-time-ensemble` | No value; off by default | Use raw CA predictions instead of the ensemble. |
| `--compare-ca-predictions` | No value; off by default | Compare raw and ensemble CA predictions on GBIF test data; requires `--skip-training --test`. |

# Plots and tables
Can be regenerated with model checkpoints, using the different scripts, such as 

```text
hendrix/generate_tables.sh
hendrix/generate_loss_plots_plants.sh
hendrix/performance_heatmap.sh
```