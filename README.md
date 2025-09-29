# Titanic Survival Predictor 🚢

## Project Overview

This project uses a supervised machine learning model to predict whether a passenger on the Titanic would have survived or not. The model is a **Random Forest Classifier** trained on the famous Titanic dataset. The goal is to demonstrate a complete machine learning workflow, from data cleaning and preprocessing to model training and evaluation.



---

## Features

- **Data Cleaning**: Handles missing values in the `age` and `embarked` columns.
- **Feature Engineering**: Converts categorical features like `sex` and `embarked` into numerical format.
- **Model Training**: Implements a Random Forest Classifier using Scikit-learn.
- **Performance Evaluation**: Reports key metrics like Accuracy, Precision, and Recall.

---

## Technologies Used

- **Python**
- **Pandas**: For data manipulation and analysis.
- **Scikit-learn**: For building the machine learning model.
- **Seaborn**: For loading the dataset.

---

## How to Run This Project

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/titanic-survival-predictor.git](https://github.com/your-username/titanic-survival-predictor.git)
    cd titanic-survival-predictor
    ```

2.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the script:**
    ```bash
    python titanic_predictor.py
    ```

---

## Model Performance

After training, the model achieves the following performance on the test set:

- **Accuracy**: ~82%

```
Classification Report:
              precision    recall  f1-score   support

           0       0.81      0.90      0.85       105
           1       0.82      0.69      0.75        74

    accuracy                           0.82       179
   macro avg       0.82      0.80      0.80       179
weighted avg       0.82      0.82      0.81       179
```

This indicates that the model is reasonably good at predicting passenger survival, with solid precision and recall for both outcomes.