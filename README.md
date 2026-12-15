# Shopper Spectrum

### Customer Segmentation and Product Recommendations in E-Commerce

## Project Overview

Shopper Spectrum is a machine learning-based retail analytics application designed to analyze customer purchasing behavior, identify meaningful customer segments and recommend similar products using historical transaction data.

## Objectives

- Perform data cleaning and exploratory data analysis.
- Segment customers using RFM analysis and K-Means clustering.
- Evaluate clustering using inertia and silhouette scores.
- Develop an item-based collaborative filtering recommendation system.
- Deploy both machine learning modules through an interactive Streamlit application.

## Dataset

The dataset contains online retail transactions from December 2022 to December 2023.

| Parameter | Value |
|---|---:|
| Original records | 541,909 |
| Cleaned records | 392,692 |
| Unique customers | 4,338 |
| Unique product descriptions | 3,866 |
| Original features | 8 |

## Methodology

1. Data preprocessing and cleaning
2. Exploratory data analysis
3. RFM feature engineering
4. Log transformation and standardization
5. K-Means clustering
6. Cluster evaluation and interpretation
7. Item-based collaborative filtering
8. Cosine similarity-based recommendations
9. Streamlit application integration

## Customer Segmentation Results

| Segment | Customers |
|---|---:|
| High-Value | 685 |
| Regular | 1,203 |
| Occasional | 808 |
| At-Risk | 1,642 |

The four-cluster model achieved a silhouette score of approximately 0.3349. Although the two-cluster model achieved a higher silhouette score of 0.4339, four clusters were retained to support meaningful business segmentation.

## Recommendation System

The recommendation system uses a sparse product-customer interaction matrix and cosine similarity to identify five products with similar customer purchasing patterns.

## Technologies Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, SciPy, Joblib and Streamlit.

## Installation and Execution

1. Install the required libraries using `python -m pip install -r requirements.txt`.
2. Open `Shopper_Spectrum.ipynb` and execute all cells.
3. Ensure that the trained models are present inside the models folder.
4. Launch the application using `python -m streamlit run app.py`.

## Business Applications

- Targeted marketing campaigns
- Customer retention strategies
- Personalized product recommendations
- Customer loyalty programs
- Cross-selling opportunities

## Limitations

The clustering model does not use predefined customer labels. Segment names are assigned by interpreting RFM characteristics. The recommendation system depends on historical purchase interactions and may have limited performance for new or rarely purchased products. Held-out recommendation accuracy has not been evaluated.

## Conclusion

Shopper Spectrum demonstrates how machine learning can transform historical e-commerce transactions into actionable customer insights and relevant product recommendations. The integrated Streamlit application provides an accessible interface for both customer segmentation and product discovery.