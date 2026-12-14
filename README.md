# Characterizing Neural Representations at the Population and Model Levels with Compact Triplet-Derived Descriptors

This repository contains the experimental code for measuring representation dispersion across independently trained neural networks, comparing models with triplet-derived descriptors (TRDs), and selecting observation subsets with SGSO to construct compact descriptors (cTRDs).

## Setup

The reference environment uses Linux, Python 3.8.18, PyTorch 2.2.1, and CUDA 11.8. Package versions are recorded in [environment.yml](environment.yml) and [requirement.txt](requirement.txt).

Start with the [data preparation scripts](0.Experimetal_setup%28data_preparation%29/) to prepare CUB-200-2011, Stanford Cars, and ImageNet-100 inputs. Follow the Word guides in the data preparation and experiment folders for script order and file paths.

## Experiments

| Directory | Experiment |
| --- | --- |
| [`1. RD_main_experiment`](1.%20RD_main_experiment/) | Measure population-level representation dispersion across domains, architectures, and sources of training randomness. |
| [`2.Convergence_Population_Statistic`](2.Convergence_Population_Statistic/) | Estimate how population statistics converge as the number of sampled models increases. |
| [`3.cTRD_D_dataset_experiments`](3.cTRD_D_dataset_experiments/) | Benchmark SGSO and baseline observation selection methods on binary ImageNet-100 tasks. |
| [`4. cTRD_Mdataset`](4.%20cTRD_Mdataset/) | Evaluate whether observation subsets selected by SGSO generalize to independently trained models. |
| [`5. Correspondence_CKA_TRD`](5.%20Correspondence_CKA_TRD/) | Compare TRD-based model similarities with centered kernel alignment (CKA). |
