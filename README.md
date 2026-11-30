# online-retail-high-value-customers
Predicting next-period high-value customers in online retail (RFM, ML, retention playbook)
# Predicting High-Value Customer Behaviour in Online Retail

MSc thesis project (Jahangirnagar University). Which customers will be high-value next period, and how should a retailer act on it?
Data: UCI Online Retail II (1.07M transaction lines, 5,852 customers after cleaning).

## Approach
1. Cleaning: 10-step documented pipeline (1,067,371 raw lines reduced to 776,577)
2. Out-of-time design: 12-month feature window, target = top-25% spenders in the next 6 months
3. RFM segmentation: K-Means, 4 segments
4. Models: Logit/Probit, Random Forest, Gradient Boosting, LightGBM
5. Explainability and retention playbook per segment

## Key results
- Segments separated next-period high-value rates from 80.3% to 5.3%
- All models reached about 0.88 test ROC-AUC, so the simpler logistic model is recommended for transparency
- Targeting the top 20% of ranked customers captures about 71% of next-period revenue (3.6x lift)

## Run order
Run `src/01` to `src/06` in order, or open `notebooks/high_value_customer_pipeline.ipynb`.
Download the dataset first (see `data/README.md`).

## Author
Farhan Masud
