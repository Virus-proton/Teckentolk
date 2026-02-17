import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

DATA_DIR = "gest_data"

X = []
y = []

# Läs in data om den finns
if os.path.exists(DATA_DIR):
    for file in os.listdir(DATA_DIR):
        if file.endswith(".npy"):
            label = file.split("_")[1]   # A, B, C
            data = np.load(os.path.join(DATA_DIR, file))
            X.append(data)
            y.append(label)

# Om ingen data finns, skapa en "tom" modell
if len(X) == 0:
    print("Ingen data hittad. Skapar dummy-data...")
    X = np.zeros((5, 63), dtype=np.float32)  # 5 samples för att matcha n_neighbors=5
    y = np.array(["A", "A", "A", "A", "A"])

X = np.array(X, dtype=np.float32)
y = np.array(y)

model = KNeighborsClassifier(n_neighbors=1)
model.fit(X, y)

joblib.dump(model, "gesture_model.pkl")
print("Modell tränad och sparad!")
