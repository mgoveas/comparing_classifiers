# Bank Marketing Subscription Prediction

## Objective
The bank wants to predict which customers will subscribe to a term deposit based on client information and past campaign interactions. Accurate predictions help:  
- Optimize marketing campaigns  
- Reduce unnecessary calls  
- Increase conversion rates  


## Data Overview
- **Source:** UCI Bank Marketing dataset  
- **Size:** 41,188 records, 21 features  
- **Target:** `subscribed` (1 = yes, 0 = no)  
- **Features:**  
  - **Numerical:** age, campaign, previous contacts, etc.  
  - **Categorical:** job, marital, education, default, housing, loan  

**Observations:**  
- `duration` is a strong predictor but only known after the call.  
- Older clients, married clients, higher-educated clients, and clients with previous contacts are slightly more likely to subscribe.  



## Data Preprocessing
1. **Feature selection:** Focused on bank client information:  
   `['age', 'job', 'marital', 'education', 'default', 'housing', 'loan']`
2. **Transformations:**  
   - **Numerical:** `age` → median imputation + scaling (StandardScaler)  
   - **Categorical:** Impute `most_frequent` → OneHotEncoder  
3. **Pipeline:**  
   - Preprocessing wrapped in a `ColumnTransformer`  
   - Passed into `Pipeline` with classifier (Logistic Regression, KNN, Decision Tree, or SVM)  




## Modeling Approach
- Split data: 70% train, 30% test  
- Baseline accuracy: 88.76% (predicting majority class)  
- Models tested:  
  - Logistic Regression  
  - K-Nearest Neighbors (KNN)  
  - Decision Tree  
  - Support Vector Machine (SVM)  

- **Evaluation metrics:**  
  - Accuracy (train/test)  
  - Confusion matrix  
  - F1-score (important due to imbalanced target)  


## Key Takeaways
 - Logistic Regression is the most balanced model for this task.
 - Pipeline approach ensures consistent preprocessing for all models.
 - Class imbalance makes F1-score a more informative metric than accuracy alone.

### Further improvements could include:
 - Hyperparameter tuning (GridSearchCV/RandomizedSearchCV)
 - Additional feature engineering or interaction terms
 - Sampling strategies (SMOTE/undersampling)
