import pandas as pd
from pathlib import Path
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


# Moving to dataset folder
os.chdir(Path("../wine+quality")) 

red = pd.read_csv('winequality-red.csv', sep=";") # Target classification is "quality", score from 0 to 10
white = pd.read_csv('winequality-white.csv', sep=";") # Target classification is "quality", score from 0 to 10

combined = pd.concat([red, white], ignore_index=True)
def ranking(q):
    if q <= 5:
        return 0      # bad
    else:
        return 1    # good

combined["ranking"] = combined["quality"].apply(ranking)

print(combined["ranking"].value_counts())

#splitting for training, validating, and succh
x_train, x_test, y_train, y_test = train_test_split(combined[['fixed acidity', 'volatile acidity', 'citric acid',
                                                        'residual sugar', 'chlorides', 'free sulfur dioxide', 
                                                        'total sulfur dioxide', 'density', 'pH', 'sulphates',
                                                        'alcohol']], combined['ranking'], test_size=0.3, stratify=combined['ranking'], random_state=888)
# # x_train, x_validate, y_train, y_validate = train_test_split(x_trainHold, y_trainHold, test_size=0.3, stratify=y_trainHold, random_state=888)

# # standardizing data
# scaler = StandardScaler()

# x_train_scaled = scaler.fit_transform(x_train)
# x_test_scaled = scaler.transform(x_test)

feature_cols = [
    'fixed acidity', 'volatile acidity', 'citric acid',
    'residual sugar', 'chlorides', 'free sulfur dioxide',
    'total sulfur dioxide', 'density', 'pH', 'sulphates',
    'alcohol'
]

# # Convert back to DataFrames
# x_train_scaled = pd.DataFrame(
#     x_train_scaled,
#     columns=feature_cols,
#     index=x_train.index
# )

# x_test_scaled = pd.DataFrame(
#     x_test_scaled,
#     columns=feature_cols,
#     index=x_test.index
# )

x_train['ranking'] = y_train
# # x_validate['quality'] = y_validate
x_test['ranking'] = y_test

os.chdir(Path("../Data"))
x_train.to_csv('combined_training.csv', index=False)
# # x_validate.to_csv('red_validation.csv', index=False)
x_test.to_csv('combined_testing.csv', index=False)

# joblib.dump(scaler, "combined_scaler.joblib")