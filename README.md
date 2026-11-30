# Airbnb Price Prediction

### Machine Learning, Ensemble Learning, and Similarity-Based Price Anchoring

## 1. Project Overview

This project aims to predict Airbnb listing prices using machine learning techniques, natural language processing (NLP), and statistical modeling. It was developed as part of the UCSD CSE 151A Fall 2026 Machine Learning Kaggle Challenge.

The primary objective is to minimize the Root Mean Squared Error (RMSE) between predicted and actual listing prices through feature engineering, model comparison, ensemble learning, and iterative error analysis.

## 2. Dataset

The dataset contains 50,875 Airbnb listings:

- Training set: 33,538 listings
- Test set: 17,337 listings
- Target variable: Listing price

The dataset includes property characteristics, geographical information, host information, amenities, customer reviews, and textual descriptions.

## 3. Methodology

### 3.1 Data Preprocessing

- Missing value treatment
- Numerical and categorical feature processing
- Text cleaning and normalization
- Amenity extraction
- Outlier analysis

### 3.2 Feature Engineering

- Property capacity and room configuration
- Neighborhood-level features
- Host-level listing characteristics
- Interaction and ratio features
- TF-IDF text representation
- Truncated Singular Value Decomposition (SVD)
- Out-of-fold target encoding

### 3.3 Machine Learning Models

The project explores and compares multiple predictive models:

- CatBoost
- LightGBM
- Ridge Regression
- Neural Networks
- Tweedie Regression
- Weighted Ensemble Models

### 3.4 Similarity-Based Price Anchoring

A similarity-based price anchoring approach was developed to refine price predictions using comparable listings.

The method considers property characteristics, host identity, geographical location, and textual similarity while adjusting for structural differences between properties.

### 3.5 Residual Modeling

Residual modeling is used to investigate systematic prediction errors and refine estimates for selected listings, particularly unusual or high-priced properties.

## 4. Model Evaluation

The primary evaluation metric is Root Mean Squared Error (RMSE).

Cross-validation and out-of-fold predictions are used to evaluate model performance and reduce the risk of overfitting and target leakage.

The Kaggle competition uses approximately 50% of the test dataset for the public leaderboard and the remaining 50% for the final private leaderboard.

## 5. Experimental Results

| Model | Public Leaderboard RMSE |
|---|---:|
| Initial Ensemble Model | 78.27170 |
| Cross-Validated Ensemble | 77.83887 |
| Neural Network Hybrid | 78.09860 |
| Comparable Listing Specialist | 77.61270 |
| Confidence-Based Matching | 77.50024 |
| Price Anchor Residual Model | **77.12823** |
| Hurdle Tail Refinement | 77.50599 |
| Series Anchor Model | 77.20505 |

## Model Optimization and Visualization

### Kaggle Performance Across Iterations

![Kaggle Optimization History](figures/kaggle_optimization_history.png)

### Model Performance Comparison

![Model Comparison](figures/overall_model_comparison.png)

### Residual Distribution

![Residual Distribution](figures/residual_distribution.png)

### Error Concentration Analysis

![Error Concentration](figures/error_concentration.png)

### Successful and Unsuccessful Experiments

![Experiment Improvement](figures/experiment_improvement.png)


**Best Public Leaderboard RMSE: 77.12823**

The similarity-based price anchoring and residual modeling approach achieved the best public leaderboard performance among the evaluated submissions.

## 6. Key Findings

- Feature engineering and ensemble learning improved prediction performance.
- Comparable listing information provided additional predictive value.
- High-priced listings contributed disproportionately to squared prediction errors.
- More complex models did not necessarily achieve better generalization.
- Improvements in local validation did not always translate into improvements on the public leaderboard.

These findings highlight the importance of error analysis, reliable validation strategies, and careful model selection.

## 7. Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- LightGBM
- SciPy
- Jupyter Notebook

## Installation and Usage

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Authorized users should place the original competition datasets in the `data/` directory.

Run the Jupyter notebooks in the following order:

| Notebook | Description |
|---|---|
| `01_EDA.ipynb` | Exploratory data analysis |
| `02_Feature_Engineering.ipynb` | Data preprocessing and feature construction |
| `03_Baseline_Models.ipynb` | Baseline regression models |
| `04_Ensemble_Learning.ipynb` | Cross-validation and ensemble learning |
| `05_Price_Anchor_Model.ipynb` | Similarity-based price anchoring |
| `06_Error_Analysis.ipynb` | Model evaluation and error analysis |

Experimental summaries and visualizations are stored in the `results/` and `figures/` directories, respectively.

## Reproducibility

The notebooks represent reconstructed implementations of the methodologies explored during the competition. Their experimental results are distinct from the historical Kaggle leaderboard scores.

The exact historical pipeline that achieved a public leaderboard RMSE of 77.12823 has not been fully reproduced.

Access to the original competition dataset is required to run the complete experiments.


## 8. Future Improvements

- Reconstructing the complete out-of-fold prediction pipeline
- Nested cross-validation
- Advanced textual representation
- Improved high-price prediction
- More robust residual modeling
- Fully reproducible experimental workflows

## 9. Acknowledgments

This project was developed for the UCSD CSE 151A Fall 2026 Machine Learning Kaggle Challenge, with AI-assisted development, experimentation, and debugging.

Competition data and submission files are subject to the applicable course and competition rules.
