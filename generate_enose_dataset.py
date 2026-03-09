import pandas as pd
import numpy as np
import os

# Create dataset folder if not exists
os.makedirs("dataset", exist_ok=True)

np.random.seed(42)

def generate_samples(food_type, label, n_samples):
    data = []

    for _ in range(n_samples):

        # Base sensor ranges (normal food baseline)
        mq2 = np.random.uniform(200, 400)
        mq3 = np.random.uniform(150, 350)
        mq4 = np.random.uniform(100, 300)
        mq5 = np.random.uniform(200, 450)
        mq6 = np.random.uniform(180, 380)
        mq8 = np.random.uniform(90, 250)
        mq135 = np.random.uniform(250, 500)
        mq138 = np.random.uniform(200, 450)
        temp = np.random.uniform(25, 35)
        humidity = np.random.uniform(40, 70)

        # Apply adulteration pattern
        if label == "adulterated":

            if food_type == "honey":
                mq3 += np.random.uniform(100, 200)   # alcohol spike
                mq135 += np.random.uniform(100, 200) # VOC spike

            elif food_type == "milk":
                mq135 += np.random.uniform(150, 250) # ammonia spike
                mq8 += np.random.uniform(80, 150)    # hydrogen change

            elif food_type == "oil":
                mq138 += np.random.uniform(150, 250) # solvent spike
                mq2 += np.random.uniform(100, 200)   # combustible gas

        data.append([
            mq2, mq3, mq4, mq5, mq6,
            mq8, mq135, mq138,
            temp, humidity,
            food_type, label
        ])

    return data


dataset = []

foods = ["honey", "milk", "oil"]

for food in foods:
    dataset += generate_samples(food, "pure", 200)
    dataset += generate_samples(food, "adulterated", 200)

columns = [
    "mq2", "mq3", "mq4", "mq5", "mq6",
    "mq8", "mq135", "mq138",
    "temperature", "humidity",
    "food", "label"
]

df = pd.DataFrame(dataset, columns=columns)

df.to_csv("dataset/enose_data.csv", index=False)

print("✅ E-Nose dataset generated successfully!")
print("Shape:", df.shape)