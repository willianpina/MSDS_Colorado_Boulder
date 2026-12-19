<div align="center">

# Master of Science in Data Science

**Projects developed during the Master's Degree in Data Science at the University of Colorado Boulder.**

Eleven academic projects covering supervised and unsupervised learning, natural language
processing, computer vision, generative models, bioinformatics and descriptive analytics,
implemented in Python and R and documented in notebooks, reports and presentations.

[![Program: MSc Data Science](https://img.shields.io/badge/program-MSc%20Data%20Science-0F172A?style=flat-square)](#1-overview)
[![Institution: CU Boulder](https://img.shields.io/badge/institution-University%20of%20Colorado%20Boulder-1E293B?style=flat-square)](#1-overview)
[![Projects: 11](https://img.shields.io/badge/projects-11-0D9488?style=flat-square)](#2-project-index)
[![Languages: Python · R](https://img.shields.io/badge/languages-Python%20%C2%B7%20R-334155?style=flat-square)](#3-repository-structure)
[![License: MIT](https://img.shields.io/badge/license-MIT-0F172A?style=flat-square)](LICENSE)

[Project index](#2-project-index) ·
[Repository structure](#3-repository-structure) ·
[Project details](#4-predictive-analysis-of-enem-2022-performance) ·
[License](#15-license)

</div>

---

## Contents

1. [Overview](#1-overview)
2. [Project index](#2-project-index)
3. [Repository structure](#3-repository-structure)
4. [Predictive Analysis of ENEM 2022 Performance](#4-predictive-analysis-of-enem-2022-performance)
5. [BBC News Classification](#5-bbc-news-classification)
6. [Single-Cell Perturbations Analysis](#6-single-cell-perturbations-analysis)
7. [Histopathologic Cancer Detection](#7-histopathologic-cancer-detection)
8. [Disaster Tweet Classification](#8-disaster-tweet-classification)
9. [Monet-Style Image Generation with GANs](#9-monet-style-image-generation-with-gans)
10. [Invasive Species Detection](#10-invasive-species-detection)
11. [New York City Shooting Incident Data Analysis](#11-new-york-city-shooting-incident-data-analysis)
12. [Analysis of the Impacts of COVID-19](#12-analysis-of-the-impacts-of-covid-19)
13. [Data Scientist Job Market in the UK (2024)](#13-data-scientist-job-market-in-the-uk-2024)
14. [Supervised Text Classification for Marketing Analytics](#14-supervised-text-classification-for-marketing-analytics)
15. [License](#15-license)

---

## 1. Overview

This repository gathers the projects developed by Willian Pina in the Master's Degree in
Data Science at the University of Colorado Boulder. Each project lives in its own folder
and contains the notebook or report used for the analysis, together with supporting data,
helper modules or presentation material where applicable.

| Item | Value |
| --- | --- |
| Author | Willian Pina |
| Program | Master of Science in Data Science, University of Colorado Boulder |
| Number of projects | 11 |
| Main languages | Python (Jupyter notebooks) and R (R Markdown reports) |
| License | [MIT](LICENSE) |

All metrics quoted below are taken from the notebooks and reports stored in this repository
or from the previous version of this README.

---

## 2. Project index

| # | Project / area | Method and stack | Deliverable |
| ---: | --- | --- | --- |
| 1 | [Predictive Analysis of ENEM 2022 Performance](#4-predictive-analysis-of-enem-2022-performance) · Education | Supervised learning: linear regression, Random Forest regressor and classification into grade bands · Python, pandas, scikit-learn | [Notebook](<ENEM 2022 - Project/ENEM_2022_Project.ipynb>) |
| 2 | [BBC News Classification](#5-bbc-news-classification) · NLP, unsupervised learning | TF-IDF, Non-negative Matrix Factorization (NMF), KMeans, Logistic Regression · Python, NLTK, scikit-learn | [Notebook](<BBC News Classification/BBC News Classification Kaggle.ipynb>) · [Kaggle submission](<BBC News Classification/KAGGLE_SUBMISSION.PNG>) |
| 3 | [Single-Cell Perturbations Analysis](#6-single-cell-perturbations-analysis) · Bioinformatics, unsupervised learning | EDA, K-Means, DBSCAN, Agglomerative Clustering, dimensionality reduction · Python, scikit-learn | [Notebook](<Open Problems Single Cell Perturbation - Project/OPEN PROBLEMS SINGLE CELL PERTURBATIONS _MSDS.ipynb>) |
| 4 | [Histopathologic Cancer Detection](#7-histopathologic-cancer-detection) · Computer vision, medical imaging | CNN baseline, VGG-16, ResNet50, InceptionV3 · Python, TensorFlow | [Notebook](<CNN Cancer Detection Project/CNN_Cancer_Detection_Project.ipynb>) |
| 5 | [Disaster Tweet Classification](#8-disaster-tweet-classification) · NLP | LSTM variants, GRU, hyperparameter tuning · Python, TensorFlow, Keras Tuner | [Notebook](<NLP Disaster Tweets Kaggle Mini-Project/NLP_Disaster_Tweets_Kaggle_Mini_Project.ipynb>) |
| 6 | [Monet-Style Image Generation with GANs](#9-monet-style-image-generation-with-gans) · Generative models | GAN (generator and discriminator), FID / MiFID evaluation · Python, TensorFlow | [Notebook](<GAN Project/GAN-Project.ipynb>) |
| 7 | [Invasive Species Detection](#10-invasive-species-detection) · Computer vision, environmental monitoring | InceptionResNetV2 with Keras Tuner hyperparameter tuning · Python, TensorFlow | [Notebook](<Invasive Species Monitoring/Invasive- Species-Monitoring-Project.ipynb>) |
| 8 | [New York City Shooting Incident Data Analysis](#11-new-york-city-shooting-incident-data-analysis) · Public safety, descriptive analytics | Data cleaning, geospatial and temporal visualization · R, tidyverse, ggplot2, ggmap, plotly | [Project folder](<NYPD Shotting Incidents Project>) · [Report (HTML)](<NYPD Shotting Incidents Project/NYPD_Shooting_Incident_Project.html>) |
| 9 | [Analysis of the Impacts of COVID-19](#12-analysis-of-the-impacts-of-covid-19) · Public health, descriptive and predictive analytics | SEMMA methodology, Generalized Additive Models (GAM) · R, tidyverse, mgcv | [Project folder](<Analysis of the Impacts of COVID-19>) · [Report (HTML)](<Analysis of the Impacts of COVID-19/Covid_19_Project.html>) |
| 10 | [Data Scientist Job Market in the UK (2024)](#13-data-scientist-job-market-in-the-uk-2024) · Data visualization, labor market | Exploratory analysis and interactive visualizations · Python, pandas, Altair, Plotly, Streamlit | [Project folder](<Data Scientist Job Market UK>) · [Interactive app](https://huggingface.co/spaces/willianpina/trends-and-salaries) |
| 11 | [Supervised Text Classification for Marketing Analytics](#14-supervised-text-classification-for-marketing-analytics) · NLP, contextual advertising | Transformer model (DistilBERT) via ktrain · Python, TensorFlow 2.15, Docker | [Project folder](<Supervised Text Classification for Marketing Analytics>) |

---

## 3. Repository structure

| Folder | Main artifacts |
| --- | --- |
| [ENEM 2022 - Project](<ENEM 2022 - Project>) | `ENEM_2022_Project.ipynb` |
| [BBC News Classification](<BBC News Classification>) | `BBC News Classification Kaggle.ipynb`, `KAGGLE_SUBMISSION.PNG` |
| [Open Problems Single Cell Perturbation - Project](<Open Problems Single Cell Perturbation - Project>) | `OPEN PROBLEMS SINGLE CELL PERTURBATIONS _MSDS.ipynb` |
| [CNN Cancer Detection Project](<CNN Cancer Detection Project>) | `CNN_Cancer_Detection_Project.ipynb` |
| [NLP Disaster Tweets Kaggle Mini-Project](<NLP Disaster Tweets Kaggle Mini-Project>) | `NLP_Disaster_Tweets_Kaggle_Mini_Project.ipynb`, `train.csv`, `test.csv` |
| [GAN Project](<GAN Project>) | `GAN-Project.ipynb`, helper modules in `functions/`, generated figures in `figures_transformed/`, dev container configuration |
| [Invasive Species Monitoring](<Invasive Species Monitoring>) | `Invasive- Species-Monitoring-Project.ipynb`, helper modules in `functions/`, dev container configuration |
| [NYPD Shotting Incidents Project](<NYPD Shotting Incidents Project>) | `NYPD_Shooting_Incident_Project.Rmd`, `NYPD_Shooting_Incident_Project.html`, `NYPD_Shooting_Incident_Presentation.pptx`, `NYPD_Shooting_Map.png` |
| [Analysis of the Impacts of COVID-19](<Analysis of the Impacts of COVID-19>) | `Covid_19_Project.Rmd`, `Covid_19_Project.html`, source and processed CSV files |
| [Data Scientist Job Market UK](<Data Scientist Job Market UK>) | `Final_Project.ipynb`, `Final_Project.html`, `app.py` (Streamlit), `requirements.txt`, `data/` |
| [Supervised Text Classification for Marketing Analytics](<Supervised Text Classification for Marketing Analytics>) | Notebook, `Dockerfile`, `docker-compose.yml`, `requirements.txt` |

---

## 4. Predictive Analysis of ENEM 2022 Performance

Analysis of the ENEM 2022 (Exame Nacional do Ensino Médio) microdata to study the factors
associated with student performance and to forecast outcomes with supervised learning.

- **Data:** ENEM 2022 microdata from the official INEP portal, with 3,476,105 entries and 30 variables covering demographics and performance.
- **Preparation:** removal of features with more than 60% missing values, imputation of the remaining missing values (median or mode according to the variable), correlation analysis and univariate feature selection (ANOVA F-test) keeping the top 20 features for the target `FINAL_GRADE`. Q006 (family income range) had the highest F-test score.
- **Regression:** linear regression and Random Forest regressor on `FINAL_GRADE`; both showed low explanatory power (Random Forest R² of approximately -0.021).
- **Classification:** `FINAL_GRADE` segmented into five bands (A to E), together with age (`TP_FAIXA_ETARIA`) and income (`Q006`) segments.

| Classification metric | Value |
| --- | ---: |
| Overall accuracy | 26.28% |
| ROC-AUC, class 0 / class 4 | 0.63 / 0.63 |
| ROC-AUC, class 2 (lowest) | 0.52 |
| Micro-average and macro-average ROC-AUC | 0.59 |

The notebook notes that the model identifies the extreme bands (classes 0 and 4) better than the intermediate ones, and lists feature engineering, hyperparameter tuning and handling of class imbalance as improvement paths.

Notebook: [ENEM_2022_Project.ipynb](<ENEM 2022 - Project/ENEM_2022_Project.ipynb>)

---

## 5. BBC News Classification

Kaggle notebook analysis of the BBC News dataset, whose articles are labeled into five
categories (business, tech, sports, entertainment and politics), combining unsupervised
topic modeling and supervised classification.

- **EDA:** category distribution, article length distribution, tokenization, stemming, lemmatization and word statistics.
- **Feature extraction:** TF-IDF vectorization and chi-squared selection of the top 2,000 features (1,490 documents).
- **Unsupervised models:** Non-negative Matrix Factorization (NMF) for topic extraction, with grid search over hyperparameters, and KMeans; Kaggle submission of the unsupervised results.
- **Supervised comparison:** Logistic Regression trained on increasing shares of the labeled training data.

| Model | Training data used | Test accuracy |
| --- | ---: | ---: |
| Logistic Regression | 10% | 71.48% |
| Logistic Regression | 20% | 92.28% |
| Logistic Regression | 50% | 95.30% |
| Logistic Regression | 100% | 95.97% |
| KMeans (no labels during training) | 100% | 86.24% |

The notebook also discusses the limitations of scikit-learn's Non-negative Matrix Factorization implementation.

Notebook: [BBC News Classification Kaggle.ipynb](<BBC News Classification/BBC News Classification Kaggle.ipynb>) · Submission record: [KAGGLE_SUBMISSION.PNG](<BBC News Classification/KAGGLE_SUBMISSION.PNG>)

---

## 6. Single-Cell Perturbations Analysis

Unsupervised learning project on the Kaggle *Open Problems – Single-Cell Perturbations*
dataset, built from human peripheral blood mononuclear cells (PBMCs) and 144 compounds from
the LINCS Connectivity Map, to study cellular responses to small-molecule drug perturbations.

- **Scope:** data gathering and provenance, formulation of the unsupervised learning problem, EDA (dataset components, correlation analysis, transformations, cleaning, outlier analysis and variance-based feature review) and unsupervised modeling.
- **Models compared:** K-Means, DBSCAN and Agglomerative Clustering, evaluated with the silhouette score.
- **Result recorded in the notebook:** Agglomerative Clustering achieved the highest silhouette score, 0.0795; most data points (607) fall into a single cluster, with the remaining clusters holding 1 to 4 points.

Notebook: [OPEN PROBLEMS SINGLE CELL PERTURBATIONS _MSDS.ipynb](<Open Problems Single Cell Perturbation - Project/OPEN PROBLEMS SINGLE CELL PERTURBATIONS _MSDS.ipynb>)

---

## 7. Histopathologic Cancer Detection

Binary image classification of small patches from digital pathology scans to identify
metastatic cancer, using a modified version of the PatchCamelyon (PCam) benchmark from Kaggle.

| Dataset characteristic | Value |
| --- | --- |
| Training images | 220,025 (130,908 labeled 0, no tumor tissue; 89,117 labeled 1, tumor tissue) |
| Test images | 57,458 |
| Image size | 96 × 96 pixels, classified on the central 32 × 32 pixel region |
| Competition metric | Area under the ROC curve (AUC-ROC) |

Models compared on AUC-ROC:

| Model | AUC-ROC | Remark recorded in the notebook |
| --- | ---: | --- |
| Basic CNN | 0.90 | Excellent performance for a basic model |
| VGG-16 | 0.98 | Best result, computationally expensive |
| ResNet50 | 0.80 | Behind VGG-16 and the basic CNN |
| InceptionV3 | 0.88 | Very good performance, more resource-efficient than VGG-16 |

Notebook: [CNN_Cancer_Detection_Project.ipynb](<CNN Cancer Detection Project/CNN_Cancer_Detection_Project.ipynb>)

---

## 8. Disaster Tweet Classification

NLP mini-project on the Kaggle disaster tweets dataset: classify whether a tweet refers to
a real disaster. The data has 7,613 training tweets and 3,263 test tweets, with fields such
as ID, text, location and keyword. The competition metric is the F1-score.

- **Models:** LSTM-based architectures, including a base LSTM, a tuned base LSTM, an LSTM with batch normalization, a stacked LSTM and a GRU architecture.
- **Result recorded in the notebook:** the Stacked LSTM obtained the best F1-score (approximately 0.727) and the best AUC-ROC (approximately 0.759).
- **Observations:** hyperparameter tuning, stacked LSTM and GRU worked; the notebook suggests Transformer architectures as a further step.

Notebook: [NLP_Disaster_Tweets_Kaggle_Mini_Project.ipynb](<NLP Disaster Tweets Kaggle Mini-Project/NLP_Disaster_Tweets_Kaggle_Mini_Project.ipynb>)

---

## 9. Monet-Style Image Generation with GANs

Generative Adversarial Network trained to generate images in the style of Claude Monet,
from the Kaggle competition that asks for 7,000 to 10,000 Monet-style images.

- **EDA:** visual comparison of Monet paintings and photos, color histograms, edge detection, Gabor filters, Fourier transform, PCA and class distribution (more photos than Monet paintings).
- **Model:** generator that maps a noise vector to an image and discriminator that distinguishes real from generated images, trained adversarially.
- **Evaluation:** FID and MiFID (Memorization-informed Fréchet Inception Distance). The notebook records FID and MiFID of approximately 3664 and notes that this high value indicates a significant difference from the reference images.
- **Suggested improvement:** CycleGAN, following the paper at https://arxiv.org/pdf/1703.10593.pdf.

Notebook: [GAN-Project.ipynb](<GAN Project/GAN-Project.ipynb>) · Folder: [GAN Project](<GAN Project>)

---

## 10. Invasive Species Detection

Computer vision project that identifies the presence of invasive hydrangea in forest
images, addressing the cost of monitoring invasive species over large areas. The Kaggle
competition metric is AUC-ROC.

| Dataset characteristic | Value |
| --- | --- |
| Training images | 2,295 |
| Test images | 1,531 |

- **Model:** InceptionResNetV2 adapted for binary classification.
- **Tuning:** Keras Tuner hyperparameter search, training with different batch sizes and callbacks (EarlyStopping, ReduceLROnPlateau), selecting the configuration with the highest validation AUC.
- **Result recorded in the notebook output:** validation AUC-ROC of 0.9979 for the best model.

Notebook: [Invasive- Species-Monitoring-Project.ipynb](<Invasive Species Monitoring/Invasive- Species-Monitoring-Project.ipynb>)

---

## 11. New York City Shooting Incident Data Analysis

Descriptive analysis of the NYPD Shooting Incident Data (Historic), which records shooting
incidents in New York City from 2006 onward, is updated quarterly and reviewed by the NYPD's
Office of Management Analysis and Planning. Developed for the course *Data Science as a
Field* (Professor Dr. Jane Wall).

- **Process:** dataset and metadata description, import, cleaning (date and time conversion, type conversion, removal of unnecessary columns) and visualizations.
- **Visualizations:** incident map, incidents by victim age group, monthly incidents by perpetrator gender, and a radial chart of incidents by hour.
- **Objectives:** identify patterns that may inform prevention strategies and note variables, such as `STATISTICAL_MURDER_FLAG`, that could serve as response variables in future predictive modeling.

Dataset: [NYPD Shooting Incident Data (Historic)](https://catalog.data.gov/dataset/nypd-shooting-incident-data-historic)

Files: [Project folder](<NYPD Shotting Incidents Project>) · [R Markdown source](<NYPD Shotting Incidents Project/NYPD_Shooting_Incident_Project.Rmd>) · [Report (HTML)](<NYPD Shotting Incidents Project/NYPD_Shooting_Incident_Project.html>) · [Presentation](<NYPD Shotting Incidents Project/NYPD_Shooting_Incident_Presentation.pptx>) · [Map](<NYPD Shotting Incidents Project/NYPD_Shooting_Map.png>)

---

## 12. Analysis of the Impacts of COVID-19

Analysis of daily confirmed COVID-19 cases and deaths, focused on countries with
populations larger than Brazil.

- **Data:** Johns Hopkins CSSE time series of confirmed cases and deaths, plus the UID/ISO/FIPS lookup table for population. Variables include country, coordinates, date, cases and deaths.
- **Methodology:** SEMMA (Sample, Explore, Modify, Model, Assess). Country-level records with population greater than or equal to Brazil's were selected, reshaped from wide to long format and joined.
- **Modeling:** time series and generalized linear models were tested first; Generalized Additive Models (GAM, `mgcv`) were chosen for their flexibility with non-linear relationships, using data from the second half of 2022 onward.
- **Discussion:** the report notes limits of the available variables, possible reporting biases and the effect of vaccination and virus mutation in 2022.

Dataset: [COVID-19 Data Repository by CSSE at Johns Hopkins University](https://github.com/CSSEGISandData/COVID-19)

Files: [Project folder](<Analysis of the Impacts of COVID-19>) · [R Markdown source](<Analysis of the Impacts of COVID-19/Covid_19_Project.Rmd>) · [Report (HTML)](<Analysis of the Impacts of COVID-19/Covid_19_Project.html>)

---

## 13. Data Scientist Job Market in the UK (2024)

Exploratory analysis of data scientist job postings in the United Kingdom, from the course
*Fundamentals of Data Visualization*.

- **Objectives:** analyze salary variation across UK cities and regions; identify the most in-demand skills; assess the relationship between company ratings, remote work and salaries.
- **Variables:** company, company score, job title, date, salary, skills, estimation type, remote, city and country.
- **Visualizations:** salary boxplots by city and by country, word cloud of skills, scatter plot of company rating versus salary.
- **Findings recorded in the notebook:** London shows the widest salary range and some of the highest salaries; Leeds and Reading also show wide ranges; England has the widest range among the UK countries; Scotland and Northern Ireland show lower and more homogeneous salaries; Wales shows a relatively high median.

Dataset: [Data Scientist Job Roles in the UK (Kaggle)](https://www.kaggle.com/datasets/emreksz/datascientistjobrolesinuk)

Files: [Project folder](<Data Scientist Job Market UK>) · [Notebook](<Data Scientist Job Market UK/Final_Project.ipynb>) · [Report (HTML)](<Data Scientist Job Market UK/Final_Project.html>) · [Streamlit app source](<Data Scientist Job Market UK/app.py>) · [Interactive app on Hugging Face](https://huggingface.co/spaces/willianpina/trends-and-salaries)

---

## 14. Supervised Text Classification for Marketing Analytics

Deep learning model that identifies news headlines related to health and wellness, for
contextual advertising use cases such as the one described for the brand Theragun.

- **Data:** HuffPost headlines dataset made available by Rishabh Misra, about 200,000 headlines published between 2012 and 2018. The notebook reports 17,827 headlines in WELLNESS and 6,694 in HEALTHY LIVING.
- **Approach:** an initial model reached about 55% accuracy; the project then used the Transformer `distilbert-base-uncased` through ktrain.
- **Environment:** Docker image based on `python:3.11-slim` with TensorFlow 2.15.0 and ktrain, serving JupyterLab on port 8888, with GPU reservation in `docker-compose.yml`.

Benchmark referenced in the previous README (Dr. Vargo):

| Metric | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: |
| Class 0 | 0.88 | 0.84 | 0.86 |
| Class 1 | 0.85 | 0.89 | 0.87 |
| **Accuracy** | | | **0.86** |
| **Macro avg** | 0.86 | 0.86 | 0.86 |
| **Weighted avg** | 0.86 | 0.86 | 0.86 |

Results obtained:

| Category | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| Healthy Living | 0.80 | 0.62 | 0.70 | 1,375 |
| Wellness | 0.86 | 0.94 | 0.90 | 3,530 |
| **Accuracy** | | | **0.85** | 4,905 |
| **Macro avg** | 0.83 | 0.78 | 0.80 | 4,905 |
| **Weighted avg** | 0.85 | 0.85 | 0.84 | 4,905 |

Wellness headlines are detected with high precision and recall; Healthy Living recall is the main point identified for improvement.

Files: [Project folder](<Supervised Text Classification for Marketing Analytics>) · [Notebook](<Supervised Text Classification for Marketing Analytics/Supervised_Text_Classification_for_Marketing_Analytics_Final_Project.ipynb>) · [Dockerfile](<Supervised Text Classification for Marketing Analytics/Dockerfile>)

---

## 15. License

This repository is distributed under the [MIT License](LICENSE).

<div align="center">

<sub>Master of Science in Data Science · University of Colorado Boulder · Willian Pina</sub>

</div>
