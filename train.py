# Import libraries
import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Flatten, Dot, Dense
from tensorflow.keras.optimizers import Adam

# Load dataset
data = pd.read_csv("amazon.csv")

print("Columns:", data.columns)
print(data.head())

# Remove missing values
data = data.dropna()

# Safe sampling
data = data.sample(min(5000, len(data)), random_state=42)

# Select product column
product_col = 'product_name'

# Ensure rating is numeric
data['rating'] = pd.to_numeric(data['rating'], errors='coerce')

# Drop again after conversion
data = data.dropna()

# Create dummy user_id if needed
if 'user_id' not in data.columns:
    data['user_id'] = np.arange(len(data))

# Encode
user_encoder = LabelEncoder()
product_encoder = LabelEncoder()

data['user'] = user_encoder.fit_transform(data['user_id'])
data['product'] = product_encoder.fit_transform(data[product_col])

# Convert to correct dtype 🔥
users = data['user'].astype('int32')
products = data['product'].astype('int32')
ratings = data['rating'].astype('float32')

# Count
num_users = len(np.unique(users))
num_products = len(np.unique(products))

print("Users:", num_users)
print("Products:", num_products)

# Model
user_input = Input(shape=(1,))
product_input = Input(shape=(1,))

user_embedding = Embedding(num_users, 50)(user_input)
product_embedding = Embedding(num_products, 50)(product_input)

user_vec = Flatten()(user_embedding)
product_vec = Flatten()(product_embedding)

dot = Dot(axes=1)([user_vec, product_vec])
output = Dense(1, activation='relu')(dot)

model = Model([user_input, product_input], output)
model.compile(optimizer=Adam(), loss='mse')

# Train (20 epochs)
model.fit(
    [users, products],
    ratings,
    epochs=20,
    batch_size=64
)

# Save model
model.save("model.h5")

# Save encoders
with open("encoders.pkl", "wb") as f:
    pickle.dump((user_encoder, product_encoder), f)

print("✅ Training completed successfully")