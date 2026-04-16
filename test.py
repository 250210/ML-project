import pandas as pd

# Load dataset
data = pd.read_csv("amazon.csv")

# Clean
data = data.dropna()
product_col = "product_name"

# Remove duplicates
data = data.drop_duplicates(subset=[product_col])

# User input
user_input = input("🔍 Enter product name: ").lower()

# 🚫 Words to ignore (important 🔥)
ignore_words = ["cable", "adapter", "wire", "charger"]

# Filter matching products
def is_valid(name):
    name = name.lower()
    if user_input in name:
        for word in ignore_words:
            if word in name:
                return False
        return True
    return False

matches = data[data[product_col].apply(is_valid)]

# If no match
if matches.empty:
    print("\n❌ No exact product found, showing closest results...\n")
    matches = data[data[product_col].str.lower().str.contains(user_input)]

# Show matches
print("\n🔎 Top Matching Products:\n")

for i, p in enumerate(matches[product_col].head(3), 1):
    print(f"{i}. {p}\n")

# 🔥 Recommendation based on category
if not matches.empty:
    category = matches.iloc[0]['category']
    recommendations = data[data['category'] == category]

    print("🔝 Recommended Products:\n")

    for i, p in enumerate(recommendations[product_col].head(5), 1):
        print(f"{i}. {p}\n")