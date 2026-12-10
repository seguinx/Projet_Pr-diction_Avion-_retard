
import os
import requests
import joblib
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# Charger le .env situé dans le dossier PROJET
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)

API_KEY = os.getenv("RAPIDAPI_KEY")
API_HOST = os.getenv("RAPIDAPI_HOST")

if not API_KEY or not API_HOST:
    raise ValueError("Clé API ou Host introuvable dans le fichier .env")

url = "https://aerodatabox.p.rapidapi.com/flights/number/AS2223"

headers = {
    "X-RapidAPI-Key": API_KEY,
    "X-RapidAPI-Host": API_HOST
}

response = requests.get(url, headers=headers, timeout=30)

data = response.json()
print(data[0].keys())

print("Statut HTTP :", response.status_code)
print("Réponse API :")
print(response.text)

MODEL_DIR = Path(__file__).resolve().parent / "models"

encoder = joblib.load(MODEL_DIR / "volarus_encoder.pkl")
model = joblib.load(MODEL_DIR / "volarus_best_random_forest.pkl")

flight_data = {
    "Origin": "PSP",
    "Dest": "STS",
    "CRSElapsedTime": 105,
    "Distance": 768.7,
    "OriginState": "CA",
    "DestState": "CA",
    "DepTimeBlk": "1300-1359",
    "ArrTimeBlk": "1400-1459",
    "DayofMonth": 12,
    "Month_sin": 0,
    "Month_cos": 0,
    "DayOfWeek_sin": 0,
    "DayOfWeek_cos": 0,
    "ArrTime_sin": 0,
    "ArrTime_cos": 0
}

input_df = pd.DataFrame([flight_data])

encoded_data = encoder.transform(input_df)

print("\n========== TEST ENCODAGE ==========")
print("Forme des données :", encoded_data.shape)

prediction = model.predict(encoded_data)[0]

print("\n========== PREDICTION ==========")
print("Résultat :", int(prediction))
print(
    "Retard probable"
    if prediction == 1
    else "Vol probablement à l'heure"
)