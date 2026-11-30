# Online Shopping Return Prediction

## About the project

For our EDS project, we worked on predicting whether an online shopping order may be returned or not. We used historical e-commerce order data and tried different machine learning models to understand how well the available information can predict returns.

The project is mainly for studying return patterns. The prediction should not be used to reject a customer's genuine return or refund request.

## Dataset

We used the e-commerce dataset available on Kaggle:

[Online Shopping Dataset – Kaggle](https://www.kaggle.com/datasets/hakdevelopment/e-commerce-dataset?resource=download)

The cleaned files used in our experiments are available in the `Dataset` folder:
- `cleaned_train.csv` – labelled training data
- `cleaned_test.csv` – test data without return labels

The training file contains the `returned` target column. The test file does not contain actual return labels, so its predictions are not verified outcomes.

## Features used

The model uses 14 input features related to customers, products, purchase history, delivery, browsing and payment:
- Customer age, product price, discount percentage and product rating
- Past purchase count and past return rate
- Delivery delay, session length and number of product views
- Coupon usage, device type, product category, shipping method and payment method

The `order_id` column is kept only to identify test predictions. It is not used as a model feature.

## Project folders

| Folder / file | What it contains |
|---|---|
| `Code/` | Main Python implementation |
| `Notebooks/` | Jupyter notebook used for data exploration and model evaluation |
| `Dataset/` | Cleaned training and test CSV files |
| `Results/` | Evaluation tables, plots, predictions and saved model |
| `Documentation/` | Presentation files |
| `requirements.txt` | Required Python libraries |

## Models and methodology

We compared a majority-class baseline, Logistic Regression, Random Forest and HistGradientBoosting (Gradient Boosting).

The main Python workflow includes:
1. Loading and checking the datasets
2. Cleaning numerical and categorical features
3. Exploratory data analysis
4. An 80/20 stratified development and hold-out split
5. Five-fold stratified cross-validation
6. Model comparison and hyperparameter tuning
7. Decision-threshold selection using out-of-fold predictions
8. Ablation study and hold-out evaluation
9. Error analysis and permutation feature importance
10. Training on all labelled data and generating predictions for the unlabelled test set

## How to run the Python code

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the model from the repository's main folder:

```bash
python Code/return_prediction.py --train Dataset/cleaned_train.csv --test Dataset/cleaned_test.csv --out Results_Reproduced
```

The script creates the output folder and saves the evaluation tables, graphs, predictions and trained model there.

To open the notebook, open `Notebooks/EDS_Return_Prediction_Evaluation.ipynb` in Jupyter Notebook, JupyterLab or Google Colab. Upload the two CSV files from `Dataset/` when running it in Colab and update the file paths if needed.

## Results

The `Results` folder contains the final run outputs used with the presentation, including:
- Model comparison and tuning results
- Hold-out metrics and confusion matrix
- ROC and precision-recall curves
- Ablation results
- Feature importance
- Error analysis by category
- Predictions for the unlabelled test dataset

The final hold-out ROC-AUC is approximately **0.5934**. This shows that the model has limited predictive performance, so the results should be interpreted carefully.

## Project presentation

- [PowerPoint presentation](01_Final_Presentation.pptx)
- [PDF presentation](02_Final_Presentation.pdf)

## Project demonstration

**Demonstration video link:** To be added after the team records and uploads the project demonstration.

The video is a required part of the course submission. Once it is uploaded, add its public link here.

## References

1. Mishra, A., & Dutta, P. (2024). *Return management in e-commerce firms: A machine learning approach to predict product returns and examine variables influencing returns*. Journal of Cleaner Production, 477, 143802.
2. Zhu, Y., Li, J., He, J., Quanz, B. L., & Deshpande, A. A. (2018). *A Local Algorithm for Product Return Prediction in E-Commerce*. Proceedings of IJCAI-18, 3718–3724.
3. Karl, D. (2025). *Forecasting e-commerce consumer returns: A systematic literature review*. Management Review Quarterly, 75, 1–56.
