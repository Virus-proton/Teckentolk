import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder

DATA_DIR = "gest_data"

X = []
y = []

# Läs in data från alla undermappar (A, B, C, ...)
if os.path.exists(DATA_DIR):
    for letter_folder in os.listdir(DATA_DIR):
        folder_path = os.path.join(DATA_DIR, letter_folder)
        if os.path.isdir(folder_path):
            for file in os.listdir(folder_path):
                if file.endswith(".npy"):
                    data = np.load(os.path.join(folder_path, file))
                    X.append(data)
                    y.append(letter_folder.upper())

# Om ingen data finns, skapa dummy-data
if len(X) == 0:
    print("Ingen data hittad. Skapar dummy-data...")
    X = np.zeros((5, 63), dtype=np.float32)
    y = np.array(["A", "A", "A", "A", "A"])

X = np.array(X, dtype=np.float32)
y = np.array(y)

# Konvertera labels till numeriska värden
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)
y_categorical = to_categorical(y_encoded, num_classes=num_classes)

# Skapa en enkel feedforward Keras-modell
model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),
    Dense(128, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Träna modellen
model.fit(X, y_categorical, epochs=50, batch_size=16)

# Spara modellen i .keras-format (kompatibel med Keras 3)
model.save("gesture_model.keras")
print("Modell tränad och sparad som gesture_model.keras!")

# Räkna antal datapunkter per bokstav
unique_letters, counts = np.unique(y, return_counts=True)

print("\n📊 Data per bokstav:")
total_samples = len(y)

for letter, count in zip(unique_letters, counts):
    print(f"Bokstav {letter}: {count} st")

average_per_letter = total_samples / len(unique_letters)

print("\n📈 Sammanfattning:")
print(f"Totalt antal datapunkter: {total_samples}")
print(f"Antal bokstäver: {len(unique_letters)}")
print(f"Snitt datapunkter per bokstav: {average_per_letter:.2f}")

# Spara LabelEncoder så vi kan mappa tillbaka index -> bokstav
import pickle
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)