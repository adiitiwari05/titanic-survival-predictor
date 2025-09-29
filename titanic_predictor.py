# titanic_predictor.py

import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def load_and_clean_data():
    """
    Loads the Titanic dataset from Seaborn, handles missing values,
    and encodes categorical features.
    """
    print("Loading and cleaning data...")
    # Load the raw dataset
    df = sns.load_dataset('titanic')

    # --- Data Cleaning ---
    # Fill missing 'age' with the average age. It's a simple but effective strategy.
    df['age'].fillna(df['age'].mean(), inplace=True)
    
    # Fill the two missing 'embarked' rows with the most common port 'S'.
    df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

    # Convert 'sex' and 'embarked' into numbers the model can understand.
    df['sex'] = df['sex'].map({'male': 0, 'female': 1})
    df['embarked'] = df['embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    
    # Drop columns that won't help our prediction.
    # 'deck' has too many missing values, others are redundant.
    df.drop(['deck', 'embark_town', 'alive', 'class', 'who', 'adult_male', 'alone'], axis=1, inplace=True)
    
    print("Data cleaning complete.")
    return df

def train_and_evaluate_model(df):
    """
    Splits the data, trains a RandomForest model, and evaluates its performance.
    """
    print("Preparing data for the model...")
    # 'survived' is our target, everything else is a feature.
    X = df.drop('survived', axis=1)
    y = df['survived']

    # Splitting data: 80% for training, 20% for testing.
    # random_state ensures we get the same split every time.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training the Random Forest model...")
    # n_estimators=100 means we're building 100 decision trees.
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    print("Evaluating the model...")
    # Let's see how the model does on the data it's never seen.
    y_pred = model.predict(X_test)
    
    # --- Print Results ---
    accuracy = accuracy_score(y_test, y_pred)
    print("\n--- Model Performance ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("-------------------------\n")
    
    return model

# This is the standard Python way to make a script runnable.
if __name__ == "__main__":
    # Run the whole pipeline
    cleaned_df = load_and_clean_data()
    trained_model = train_and_evaluate_model(cleaned_df)
    
    print("Script finished successfully!")