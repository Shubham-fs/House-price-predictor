import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

df = pd.read_csv('train.csv')

df = df[['GrLivArea', 'BedroomAbvGr', 'SalePrice']].dropna()

X = df[['GrLivArea', 'BedroomAbvGr']]
y = df['SalePrice']

model = LinearRegression()
model.fit(X, y)

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained successfully!")
print(f"   Rows used: {len(df)}")
print(f"   R² Score: {model.score(X, y):.4f}")