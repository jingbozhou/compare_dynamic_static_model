# Dynamic adaptation improves AI-assisted crop trait prediction

This repository accompanies the manuscript **“Dynamic adaptation improves AI-assisted crop trait prediction”** by Jing-Bo Zhou, Zhi-Dong Wang, Cong Tan, Chon-Kit Kenneth Chan, Jun-Liang Zhao, Yi-Bo Chen, Cheng-Dao Li, and Hai-Fei Hu.

We investigate whether observations from a target environment improve crop trait prediction for unseen accessions relative to models fitted to pooled multi-environment data. The study evaluates CatBoost, deep neural networks (DNNs), and TabPFN across six datasets spanning five crop species. Dynamic adaptation is evaluated as a prediction strategy rather than as a new learning algorithm.

The repository contains data preparation notebooks, scripts for benchmarking prediction strategies, and scripts for the Rice_3k learning curve experiments. The original datasets and some upstream intermediate files must be obtained separately (see [Data sources](#data-sources) and [Reproduction scope](#reproduction-scope)).

## Contents

- [Prediction strategies](#prediction-strategies)
- [Data sources](#data-sources)
- [System requirements and installation](#system-requirements-and-installation)
- [Repository organization](#repository-organization)
- [Reproduction workflow](#reproduction-workflow)
- [Outputs and evaluation](#outputs-and-evaluation)
- [Correspondence to manuscript figures](#correspondence-to-manuscript-figures)
- [Reproduction scope](#reproduction-scope)
- [Citation and contact](#citation-and-contact)

## Prediction strategies

| Strategy | Training or inference procedure | Manuscript labels |
| --- | --- | --- |
| FitAll | Fit a single model using training records pooled across all environments. Evaluate separately in each target environment. | CB_FitAll, DNN_FitAll |
| FitOne | Fit a separate model using only training observations from the target environment. | CB_FitOne, DNN_FitOne |
| FT | Fit a pooled model, then update it with training observations from the target environment. | CB_FT, DNN_FT |
| tabPFN_Dy | Use a pretrained tabular foundation model, with local training observations as context for prediction in the target environment. | tabPFN_Dy |

All strategies use the same held-out accessions for a given trait–environment task. The target environment is represented in the training data; this is not a leave-one-environment-out benchmark. Secondary phenotypic traits measured in the same environment are used as predictors when available, in addition to environmental descriptors and gene-based features.

## Data sources

The following datasets and original publications provide the phenotype and genotype resources used in the study. Dataset names are those used in the manuscript; some repository filenames retain the original population labels.

| Dataset | Crop | Focal traits in the manuscript | Evaluated trait–environment tasks | Original source |
| --- | --- | --- | ---: | --- |
| Rice_3k | Rice | GYPP, TGW, GLWR, HD, PH, GPP, SSR, TN | 104 | Ma et al. (2025), [Molecular Plant](https://doi.org/10.1016/j.molp.2025.03.007) |
| Rice_18k | Rice | HD, CL, LA, LW, PN, LL, PL, PH | 24 | Wei et al. (2024), [Science](https://doi.org/10.1126/science.adm8762) |
| Cowpea_300 | Cowpea | PL, PSC, PStC, PPC, SPC, TSW | 12 | Wu et al. (2024), [Nature Genetics](https://doi.org/10.1038/s41588-024-01722-w) |
| Soybean_2k | Soybean | PH, VBN, LL, MD, HSW, AGB | 52 | Liu et al. (2020), [Cell](https://doi.org/10.1016/j.cell.2020.05.023); [CropGS-Hub](https://doi.org/10.1093/nar/gkad1062) |
| Millet_600 | Foxtail millet | TGW, GWPP, PNPP | 16 | He et al. (2024), [Molecular Plant](https://doi.org/10.1016/j.molp.2023.12.017) |
| Barley_600 | Barley | HD, PH | 35 | Yuan et al. (2025), [GigaScience](https://doi.org/10.1093/gigascience/giae121) |

Task counts refer to the focal comparisons reported in Figure 2, not necessarily every trait processed by the scripts. Several scripts also analyze additional traits.

**Trait abbreviations:** GYPP, grain yield per plant; TGW, thousand-grain weight; GLWR, grain length-to-width ratio; HD, heading date; PH, plant height; GPP, grains per panicle; SSR, seed-setting rate; TN, tiller number; CL, culm length; LA, leaf angle; LW, leaf width; PN, panicle number; LL, leaf length; PL, panicle length (rice) or pod length (cowpea); PSC, pod sugar content; PStC, pod starch content; PPC, pod protein content; SPC, seed protein content; TSW, thousand-seed weight; VBN, valid branch number; MD, maturity date; HSW, hundred-seed weight; AGB, aboveground biomass; GWPP, grain weight per plant; PNPP, panicle number per plant. Soybean source codes include `PLH` (PH) and `OB` (AGB).

Candidate gene information was obtained from published resources, including [Abbai et al. (2019)](https://doi.org/10.1111/pbi.13087), [Simon et al. (2023)](https://doi.org/10.3389/fpls.2023.1247014), [Zhang et al. (2022)](https://doi.org/10.1111/pbi.13682), and [He et al. (2023)](https://doi.org/10.1038/s41588-023-01423-w). Consult the manuscript for species-specific homology assignments and candidate gene selection criteria.

Download data using the data availability statements of the original publications and databases. Retain the original sample identifiers and record the reference genome version used for gene coordinates. The DOI links are source references, not links to preprocessed model inputs.

## System requirements and installation

A Linux workstation or compute server is recommended. CatBoost can run on CPUs; the DNN scripts automatically select CUDA when available and otherwise use the CPU. The posted TabPFN scripts use CUDA and require a compatible NVIDIA GPU, driver, PyTorch build, and access to the appropriate pretrained checkpoints.

Clone the repository:

```bash
git clone https://github.com/jingbozhou/compare_dynamic_static_model.git
cd compare_dynamic_static_model
```

Create a separate Python environment. The following is a suggested setup (the repository does not currently provide a pinned environment file):

```bash
conda create -n crop-dynamic python=3.11 -y
conda activate crop-dynamic
python -m pip install numpy pandas scipy scikit-learn catboost openpyxl mpire scikit-allel jupyterlab
# Install a PyTorch build appropriate for your CUDA driver from https://pytorch.org/get-started/locally/
python -m pip install tabpfn
```

| Software | Role |
| --- | --- |
| NumPy, pandas, SciPy | Data processing and evaluation |
| scikit-learn | Feature scaling and regression metrics |
| CatBoost | FitAll, FitOne, and FT |
| PyTorch | DNN and TabPFN execution |
| TabPFN | Local context-based regression; use a package release supporting the TabPFN 2.6 checkpoint and API |
| JupyterLab, openpyxl | Notebook execution and Excel input/output |
| scikit-allel, PLINK 2, Bash | Genotype processing and candidate-gene variant extraction where applicable |
| MPire | Parallel gene processing and CatBoost learning curves |

Installation references: [PyTorch](https://pytorch.org/get-started/locally/), [TabPFN](https://github.com/PriorLabs/TabPFN), [PLINK 2](https://www.cog-genomics.org/plink/2.0/). Install PLINK 2 separately and ensure it is available on your PATH. Obtain any required model access credentials/checkpoints according to the TabPFN documentation.

Verify the GPU and the model-version API before running TabPFN:

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "from tabpfn.constants import ModelVersion; print(ModelVersion.V2_6)"
```

Most CatBoost scripts request 48 threads; adjust `thread_count` or `--threads` to available CPU resources. The CatBoost learning curve runs three traits in parallel by default with 48 threads each; reduce `N_JOBS` and/or `thread_count` on smaller systems. Record actual package versions (e.g., `python -m pip freeze > environment-versions.txt`) and hardware for repeat runs.

## Repository organization

All files are located at the repository root. The numbered filename prefixes indicate analysis stages and dataset-specific implementations; they are not a single executable pipeline.

### Data preparation notebooks

Within each dataset, follow the indicated order. Phenotype preparation and gene-feature preparation may be performed independently before merging.

#### Rice_3k

1. [coo-1-0-0-0-Rice_3k-get-153-hap-frequency.ipynb](coo-1-0-0-0-Rice_3k-get-153-hap-frequency.ipynb) — Aggregate existing per-gene haplotype frequencies.
2. [coo-1-0-0-1-Rice_3k-get-phe.ipynb](coo-1-0-0-1-Rice_3k-get-phe.ipynb) — Reshape phenotype workbook.
3. [coo-1-0-0-2-Rice_3k-combine-data-split.ipynb](coo-1-0-0-2-Rice_3k-combine-data-split.ipynb) — Merge and split.

#### Rice_18k

1. [coo-1-0-1-0-Rice_18k-get-phen-data.ipynb](coo-1-0-1-0-Rice_18k-get-phen-data.ipynb) — Reshape phenotypes.
2. [coo-1-0-1-1-Rice_18k-get-150-gene-list.ipynb](coo-1-0-1-1-Rice_18k-get-150-gene-list.ipynb) — Obtain candidate gene coordinates.
3. [coo-1-0-1-2-Rice_18k-get-150-gene-vcf.ipynb](coo-1-0-1-2-Rice_18k-get-150-gene-vcf.ipynb) — Extract gene-level variants with PLINK 2.
4. [coo-1-0-1-3-Rice_18k-get-hap-ratio.ipynb](coo-1-0-1-3-Rice_18k-get-hap-ratio.ipynb) — Construct haplotypes and frequencies.
5. [coo-1-0-1-4-Rice_18k-get-hap-freq.ipynb](coo-1-0-1-4-Rice_18k-get-hap-freq.ipynb) — Assemble gene-feature matrix.
6. [coo-1-0-1-5-Rice_18k-combine-data-split.ipynb](coo-1-0-1-5-Rice_18k-combine-data-split.ipynb) — Merge and split.

#### Cowpea_300

1. [coo-1-0-2-0-Cowpea_344-get-cowpea-phe-data.ipynb](coo-1-0-2-0-Cowpea_344-get-cowpea-phe-data.ipynb) — Reshape phenotypes.
2. [coo-1-0-2-1-Cowpea_344-get-cowpea-gene-inforation.ipynb](coo-1-0-2-1-Cowpea_344-get-cowpea-gene-inforation.ipynb) — Prepare gene information.
3. [coo-1-0-2-2-Cowpea_344-get-cowpea-hap-ratio.ipynb](coo-1-0-2-2-Cowpea_344-get-cowpea-hap-ratio.ipynb) — Construct haplotypes and frequencies from SNP table.
4. [coo-1-0-2-3-Cowpea_344-get-hap-freq.ipynb](coo-1-0-2-3-Cowpea_344-get-hap-freq.ipynb) — Assemble gene-feature matrix.
5. [coo-1-0-2-4-Cowpea_344-get-cowpea-phe-data-split.ipynb](coo-1-0-2-4-Cowpea_344-get-cowpea-phe-data-split.ipynb) — Merge and split.

#### Soybean_2k

1. [coo-1-0-3-0-soybean-2k-gene_region.ipynb](coo-1-0-3-0-soybean-2k-gene_region.ipynb) — Prepare candidate gene regions.
2. [coo-1-0-3-1-soybean-2k-get_vcf.ipynb](coo-1-0-3-1-soybean-2k-get_vcf.ipynb) — Extract gene-level variants with PLINK 2.
3. [coo-1-0-3-2-soybean-2k-hap_ratio.ipynb](coo-1-0-3-2-soybean-2k-hap_ratio.ipynb) — Construct haplotypes and frequencies.
4. [coo-1-0-3-3-soybean-2k-hap_freq.ipynb](coo-1-0-3-3-soybean-2k-hap_freq.ipynb) — Assemble gene-feature matrix.
5. [coo-1-0-3-4-soybean-2k-get-phe.ipynb](coo-1-0-3-4-soybean-2k-get-phe.ipynb) — Reshape phenotype table.
6. [coo-1-0-3-5-soybean-2k-comb-data-split.ipynb](coo-1-0-3-5-soybean-2k-comb-data-split.ipynb) — Merge and split.

#### Millet_600

1. [coo-1-0-3-1-Foxtail_millet_1844-get-hap-ratio.ipynb](coo-1-0-3-1-Foxtail_millet_1844-get-hap-ratio.ipynb) — Construct haplotypes from per-gene SNP tables.
2. [coo-1-0-3-2-Foxtail_millet_1844-get-hap-freq.ipynb](coo-1-0-3-2-Foxtail_millet_1844-get-hap-freq.ipynb) — Assemble gene-feature matrix.
3. [coo-1-0-3-3-Foxtail_millet_680-comb-data-split.ipynb](coo-1-0-3-3-Foxtail_millet_680-comb-data-split.ipynb) — Merge and split.

#### Barley_600

1. [coo-6-1-0-0-Barley-600-get-vcf.ipynb](coo-6-1-0-0-Barley-600-get-vcf.ipynb) — Extract gene-level variants with PLINK 2 using homolog coordinates.
2. [coo-6-1-0-1-Barley-600-get-hap-ratio.ipynb](coo-6-1-0-1-Barley-600-get-hap-ratio.ipynb) — Construct haplotypes and frequencies.
3. [coo-6-1-0-2-Barley-600-get-hap-freq.ipynb](coo-6-1-0-2-Barley-600-get-hap-freq.ipynb) — Assemble gene-feature matrix.
4. [coo-6-1-0-3-Barley-600-data-split.ipynb](coo-6-1-0-3-Barley-600-data-split.ipynb) — Merge and split.

### Model benchmarking scripts

| Dataset | CatBoost | DNN | TabPFN |
| --- | --- | --- | --- |
| Rice_3k | [coo-2-0-0-0-run_cb_rice_3k.py](coo-2-0-0-0-run_cb_rice_3k.py) | [coo-2-0-0-1-run_dnn_rice_3k.py](coo-2-0-0-1-run_dnn_rice_3k.py) | [coo-2-0-0-2-run_tabPFN_rice_3k.py](coo-2-0-0-2-run_tabPFN_rice_3k.py) |
| Rice_18k | [coo-2-0-1-0-run_cb_rice_18k.py](coo-2-0-1-0-run_cb_rice_18k.py) | [coo-2-0-1-1-run_dnn_rice_18k.py](coo-2-0-1-1-run_dnn_rice_18k.py) | [coo-2-0-1-2-run_tabPFN_rice_18k.py](coo-2-0-1-2-run_tabPFN_rice_18k.py) |
| Cowpea_300 | [coo-2-0-2-0-run_cb_cowpea_300.py](coo-2-0-2-0-run_cb_cowpea_300.py) | [coo-2-0-2-1-run_dnn_cowpea_300.py](coo-2-0-2-1-run_dnn_cowpea_300.py) | [coo-2-0-2-2-run_tabPFN_cowpea_300.py](coo-2-0-2-2-run_tabPFN_cowpea_300.py) |
| Soybean_2k | [coo-2-0-3-0-run_cb_soybean_2k.py](coo-2-0-3-0-run_cb_soybean_2k.py) | [coo-2-0-3-1-run_dnn_soybean_2k.py](coo-2-0-3-1-run_dnn_soybean_2k.py) | [coo-2-0-3-2-run_tabPFN_soybean_2k.py](coo-2-0-3-2-run_tabPFN_soybean_2k.py) |
| Millet_600 | [coo-6-0-0-0-run_cb_millet_680.py](coo-6-0-0-0-run_cb_millet_680.py) | [coo-6-0-0-1-run_dnn_millet_680.py](coo-6-0-0-1-run_dnn_millet_680.py) | [coo-6-0-0-2-run_tabPFN_millet_680.py](coo-6-0-0-2-run_tabPFN_millet_680.py) |
| Barley_600 | [coo-6-0-0-0-run_cb_barley_600.py](coo-6-0-0-0-run_cb_barley_600.py) | [coo-6-0-0-1-run_dnn_barley_600.py](coo-6-0-0-1-run_dnn_barley_600.py) | [coo-6-0-0-2-run_tabPFN_barley_600.py](coo-6-0-0-2-run_tabPFN_barley_600.py) |

### Learning curve scripts

- [rice_3k_learning_curve_CB_mpirun.py](rice_3k_learning_curve_CB_mpirun.py): CatBoost learning curves for FitAll, FitOne and FT.
- [rice_3k_tabpfn_dy_learning_curve.py](rice_3k_tabpfn_dy_learning_curve.py): TabPFN learning curves.

## Reproduction workflow

### Step 1. Prepare phenotypes and genotypes

Download the original data for the selected dataset. Organize the local inputs and outputs in a writable directory. For example, the following layout may be used locally (it is not an existing directory structure in this repository):

```text
data/
  Rice_3k/
    rawData/
    phen_matrix.txt
    6000sample_150gene_hap_per.txt
    trainTestData/
  Rice_18k/
  Cowpea_300/
  Soybean_2k/
  Millet_600/
  Barley_600/
```

**Before running any notebook or script**, replace the original machine-specific absolute and relative paths with local paths. In particular, review `WORK_DIR`, `PHENOTYPE_FILE`, `HAPLOTYPE_FILE`, `OUTPUT_DIR`, `IN_PATH`, `OUT_DIR`, and `OUT_FILE`, as applicable. Ensure that any required output directories exist. Some variant-extraction notebooks contain separate Python and shell script fragments; save these fragments as the indicated files, adjust their paths and PLINK inputs, and execute them separately instead of treating Bash code as Python.

Run the phenotype and haplotype notebooks in the sequence listed above. The phenotype matrix should contain one row per accession–environment combination, with a unique accession identifier, environmental descriptors and numeric phenotypes. For Rice_3k, Soybean_2k, Millet_600 and Barley_600, the environment is defined by `location` and `year`; for Rice_18k and Cowpea_300 it is defined by `region`. Accession IDs are generally stored in `ID`, except Cowpea_300, which uses `Accessions`.

The gene-feature matrix contains a unique `sample` identifier and one numeric column per candidate gene. Accessions with matching SNP genotype patterns within a gene are assigned to the same haplotype group. Each gene feature represents the frequency of the accession's haplotype in the genotyped reference panel (rather than a SNP dosage or a haplotype ID). The Rice_3k frequency reference comprises approximately 6,000 genotyped rice accessions; other panels follow the corresponding dataset.

The current Rice_3k haplotype notebook aggregates existing per-gene frequency tables and requires these upstream tables and a candidate gene list. The millet notebooks require pre-extracted gene-level SNP tables and gene metadata; a prepared phenotype matrix is also required. The barley notebooks require the prepared homolog coordinate table and phenotype data (including sample ID mappings where applicable). These upstream files are not bundled.

### Step 2. Construct trait-specific training and test sets

Run the dataset-specific merge/split notebook after preparing both input matrices. For example, for Rice_3k:

```bash
jupyter lab coo-1-0-0-2-Rice_3k-combine-data-split.ipynb
```

In the notebook:

1. Merge the phenotype and gene-feature matrices using accession identifiers.
2. For each target trait, identify accessions with observed target values and assign approximately 10% of eligible accessions to the test set (seed 42). All observations of a held-out accession are excluded from its trait-specific training set. The notebooks evaluate 20,000 candidate assignments to obtain a balanced test proportion across environments using availability of records.
3. Use the accession and environment keys separately from the predictors. Exclude the target trait itself from the feature matrix; retain other phenotypes and gene-frequency features with at most 50% missing values in the training set.
4. Prefix predictor names with `fea_`. Fit feature scaling using training records. For the imputed datasets, fill missing numeric values using training-environment medians, with pooled training medians as a fallback, then scale using training statistics.
5. Export model-ready files and split quality-control summaries.

For each target trait, the generated tab-separated files have the following naming conventions:

| File | Contents |
| --- | --- |
| `data-<trait>.txt` | Combined retained records before scaling/imputation |
| `train-<trait>.txt`, `test-<trait>.txt` | Scaled numeric features with missing values retained, for CatBoost |
| `trainFill-<trait>.txt`, `testFill-<trait>.txt` | Training-derived imputation and scaling, for DNN and TabPFN |
| `id-split-manifest.tsv` | Trait-specific accession assignments |
| `id-split-balance.tsv` | Environment balance summary |
| `environment-split-counts.tsv` | Training/test counts and test proportions by trait and environment |

For example, when predicting GYPP in Rice_3k, the exact target column is `Yield_per_plant`; the CatBoost input file names are `train-Yield_per_plant.txt` and `test-Yield_per_plant.txt`.

A simplified illustrative (not real) model-ready table:

| ID | location | year | Yield_per_plant | fea_Plant_height | fea_LOC_Os01g03840 |
| --- | --- | ---: | ---: | ---: | ---: |
| example_01 | Nanning | 2023 | 24.5 | 0.32 | -0.45 |
| example_02 | Nanning | 2023 | 30.1 | -0.19 | 0.60 |

The `fea_` columns in model-ready files are scaled; the target remains in its original units. Do not manually replace the accession-level split with a random row-level split. All model comparisons must use the same accession partition and target-environment test records.

### Step 3. Train and evaluate the prediction models

After setting the path variables in the training scripts to the same `trainTestData` directory (using the appropriate `OUT_DIR` or `OUT_FILE` when required), run the three scripts for a selected dataset. For Rice_3k:

```bash
python coo-2-0-0-0-run_cb_rice_3k.py
python coo-2-0-0-1-run_dnn_rice_3k.py
python coo-2-0-0-2-run_tabPFN_rice_3k.py
```

For the other datasets, substitute the scripts in the [model benchmarking table](#model-benchmarking-scripts). The soybean CatBoost script additionally supports command-line paths and a validation-only run:

```bash
python coo-2-0-3-0-run_cb_soybean_2k.py --input-dir data/Soybean_2k/trainTestData --validate-only
python coo-2-0-3-0-run_cb_soybean_2k.py --input-dir data/Soybean_2k/trainTestData --threads 16
```

The core model settings described in the manuscript are:

| Model | Settings |
| --- | --- |
| CatBoost | 1,000 iterations for FitAll and FitOne; FT uses 1,000 pooled iterations followed by 1,000 local iterations via `init_model`. Seed 0 (explicit in some scripts, default in others). |
| DNN | Two-dimensional categorical embeddings; fully connected layers of 256 and 128 ReLU units and a scalar output; Adam, MSE, batch size 100; seed 120. Global and local training for 100 epochs at learning rate 0.0001; FT freezes transferred layers except the final linear layer and updates it for 10 epochs at 0.00001. |
| TabPFN | Local training context and pretrained tabular prior, seed 0; manuscript model version 2.6. |

The Rice_3k, soybean, millet, barley and learning curve TabPFN scripts explicitly select `ModelVersion.V2_6`. The Rice_18k and Cowpea scripts currently instantiate `TabPFNRegressor` without an explicit model version; to reproduce the manuscript, verify that their installed package/checkpoint uses the intended 2.6 model. Keep this distinction in mind when upgrading packages. Review the scripts' sample/feature limits and any skipped tasks in the logs.

### Step 4. Run the Rice_3k learning curve experiments

Use the same original trait-specific split from Step 2; do not regenerate test data at different training proportions.

```bash
python rice_3k_learning_curve_CB_mpirun.py
python rice_3k_tabpfn_dy_learning_curve.py
```

Both scripts evaluate GYPP, PH and GLWR using local sampling proportions of 1%, 2%, 5%, 10%, and 20%–100% in 10% increments. Each positive proportion is repeated 10 times using sampling without replacement, with the full original target-environment test set kept fixed. The three CatBoost strategies share the same sampled local records within a repetition.

- **CB_FitAll:** all training records from other environments plus the sampled target-environment records. At 0%, only other-environment training records are used.
- **CB_FitOne:** only the sampled local records.
- **CB_FT:** the pooled training set used by FitAll at that sampling proportion, followed by adaptation using the sampled local records.
- **tabPFN_Dy:** the sampled local records as the tabular prior's context.

The 0% baseline is computed only for CB_FitAll. Undefined PCC and insufficient training samples are retained as missing values with a status explanation; tabPFN_Dy requires at least five local training records.


## Citation and contact

No license file is currently included in the repository. Please contact the authors regarding reuse or redistribution terms, and comply with the original data and software licenses.

If you use this code or the analytical framework in your research, please cite:

Zhou, J.-B., Wang, Z.-D., Tan, C., Chan, C.-K. K., Zhao, J.-L., Chen, Y.-B., Li, C.-D., & Hu, H.-F. *Dynamic adaptation improves AI-assisted crop trait prediction.*

Please also cite the original dataset publications and the relevant software when using their resources.

