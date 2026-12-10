# Explainable software defect prediction using SHAP and a fine-tuned CodeBERT model

Code, outputs and analysis scripts for the dissertation "Explainable Software Defect Prediction Using SHAP and a Fine-Tuned CodeBERT Model" (Annanurov Azym, Master of Information Technology, Universiti Tenaga Nasional, 2026).

## What is in this repository

| Path | Content |
|---|---|
| `Thesis_Experiments_Colab_v2.ipynb` | Google Colab notebook for the main run: data matching, Stage 1 and Stage 2 fine-tuning of `microsoft/codebert-base`, Partition SHAP on 40 test files, the deletion test and the line-level summaries. |
| `full/` | Output files of the main run (configuration, class counts, token counts, Stage 1 grid, Stage 2 metrics and test predictions for the five seeds, SHAP results, deletion test, top lines, trivial predictors). `full/SUMMARY.txt` is the run summary. |
| `analysis_posthoc.py`, `analysis_extra.py` | Post hoc analyses of the saved predictions: logistic regression on log token count with and without the model probability, ROC-AUC within length bands, Wilcoxon tests and Spearman correlations. |
| `recount.py`, `recount_lines.csv` | Recount of the top-ranked lines with the corrected declaration pattern (Appendix A of the dissertation). |
| `posthoc_*.csv`, `posthoc_pooled.json` | Results written by the analysis scripts. |

## Data

* PROMISE defect data (Jureczko and Madeyski CK metrics) for Apache Ant 1.5, 1.6 and 1.7, available from the PROMISE repository (see the dissertation reference list). The three `ant-*.csv` files in `full/` are the copies used by the run.
* Source code of Apache Ant, taken from the git tags `rel/1.5`, `rel/1.6.0` and `rel/1.7.0` of the Apache Ant repository and matched to the PROMISE rows by class name. The source files are not included here. The correspondence between these tags and the PROMISE versions was not independently confirmed (see the limitations in the dissertation).

## Software

The configuration file `full/config_used.json` records PyTorch 2.14.1 (CUDA 13.0 build) and SHAP 0.54.1. The versions of Python and the Transformers library used in the Colab session are listed in Appendix D of the dissertation if they could be recovered. The post hoc analyses were run with Python 3.13, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1 and statsmodels 0.15.0.

## How to use

1. The notebook is intended to be run on a Colab GPU runtime. It reads the PROMISE files and the Apache Ant tags and writes its outputs to a folder like `full/`.
2. `analysis_posthoc.py` reads the files in `full/` and is run from the folder that contains `full/`, for example `python analysis_posthoc.py`. `analysis_extra.py` reads `shap_raw.jsonl` from the current folder, so it is run from inside `full/` (copy the script there or call it with its path).

## Citation

Azym, A. (2026). *Code and outputs for "Explainable software defect prediction using SHAP and a fine-tuned CodeBERT model"* [Data set and software]. Zenodo. DOI: [to be added after the release is archived](https://doi.org/10.5281/zenodo.25059228).
