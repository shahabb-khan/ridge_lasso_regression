# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load Dataset
dataset = pd.read_csv('./data/Melbourne_housing_FULL.csv')

# Select useful columns
cols_to_use = [
    'Suburb', 'Rooms', 'Type', 'Method', 'SellerG', 'Regionname',
    'Propertycount', 'Distance', 'CouncilArea', 'Bedroom2', 'Bathroom',
    'Car', 'Landsize', 'BuildingArea', 'Price'
]
dataset = dataset[cols_to_use]

# Fill missing values
cols_to_fill_zero = ['Propertycount', 'Distance', 'Bedroom2', 'Bathroom', 'Car']
dataset[cols_to_fill_zero] = dataset[cols_to_fill_zero].fillna(0)
dataset['Landsize'] = dataset['Landsize'].fillna(dataset.Landsize.mean())
dataset['BuildingArea'] = dataset['BuildingArea'].fillna(dataset.BuildingArea.mean())

# Drop rows where Price is missing (target variable)
dataset.dropna(inplace=True)

# One-hot encoding for categorical columns
dataset = pd.get_dummies(dataset, drop_first=True)

# Split dataset into features and target
X = dataset.drop('Price', axis=1)
y = dataset['Price']

# Train-test split
from sklearn.model_selection import train_test_split
train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.3, random_state=2)

# Linear Regression
from sklearn.linear_model import LinearRegression
reg = LinearRegression().fit(train_X, train_y)
print("Linear Regression:")
print("Train Score:", reg.score(train_X, train_y))
print("Test Score:", reg.score(test_X, test_y))
print("-" * 50)

# Lasso Regression (L1)
from sklearn.linear_model import Lasso
lasso_reg = Lasso(alpha=50, max_iter=100, tol=0.1)
lasso_reg.fit(train_X, train_y)
print("Lasso Regression:")
print("Train Score:", lasso_reg.score(train_X, train_y))
print("Test Score:", lasso_reg.score(test_X, test_y))
print("-" * 50)

# Ridge Regression (L2)
from sklearn.linear_model import Ridge
ridge_reg = Ridge(alpha=50, max_iter=100, tol=0.1)
ridge_reg.fit(train_X, train_y)
print("Ridge Regression:")
print("Train Score:", ridge_reg.score(train_X, train_y))
print("Test Score:", ridge_reg.score(test_X, test_y))
print("-" * 50)
