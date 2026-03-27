
import pandas as pd
import numpy as np

np.random.seed(42)

n = 2000

data = {
    "age": np.random.choice(["18-24","25-34","35-44","45+"], n),
    "height": np.random.choice(["<5'3","5'3-5'5",">5'5"], n),
    "income": np.random.choice(["low","mid","high"], n),
    "frustration": np.random.randint(1,6,n),
    "avg_spend": np.random.randint(500,6000,n),
}

df = pd.DataFrame(data)

# Target generation
df["purchase_intent"] = np.where(
    (df["height"]=="<5'3") & (df["frustration"]>3),
    "Likely","Unlikely"
)

df.to_csv("synthetic_data.csv", index=False)
print("Dataset Generated")
