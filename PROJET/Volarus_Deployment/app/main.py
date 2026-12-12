
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pathlib import Path
from datetime import datetime, timezone
from math import sin, cos, pi
import os
import joblib
import pandas as pd
import requests

from dotenv import load_dotenv
from app.schemas import FlightInput, FlightNumberInput


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="Volarus API",
    description="API de prédiction des retards de vols",
    version="1.0.0"
)

# Le fichier .env est dans le dossier PROJET,
# deux niveaux au-dessus du dossier app.
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_PATH)

print("Chemin .env :", ENV_PATH)
print("Fichier existe :", ENV_PATH.exists())
print("RAPIDAPI_KEY chargée :", bool(os.getenv("RAPIDAPI_KEY")))
print("RAPIDAPI_HOST chargé :", bool(os.getenv("RAPIDAPI_HOST")))

API_KEY = os.getenv("RAPIDAPI_KEY")
API_HOST = os.getenv("RAPIDAPI_HOST")


# --------------------------------------------------
# CHARGEMENT DU MODELE
# --------------------------------------------------

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

model = joblib.load(
    MODEL_DIR / "volarus_best_random_forest.pkl"
)

encoder = joblib.load(
    MODEL_DIR / "volarus_encoder.pkl"
)

model_source = "Fichiers locaux"

print("Modèle local chargé avec succès !")


# --------------------------------------------------
# CORRESPONDANCE AEROPORT / ETAT
# À compléter pour les autres aéroports.
# --------------------------------------------------

AIRPORT_STATES = {
    "PSP": "CA",
    "STS": "CA"
}


# --------------------------------------------------
# PAGE D'ACCUEIL
# --------------------------------------------------

@app.get("/")
def home():
    return FileResponse(
        Path(__file__).parent / "static" / "index.html"
    )


# --------------------------------------------------
# VERIFICATION DU SERVEUR
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "OK",
        "message": "Volarus API fonctionne correctement"
    }


@app.get("/ready")
def ready_check():
    return {
        "status": "ready",
        "model_source": model_source,
        "message": "Le modèle Volarus est chargé."
    }


# --------------------------------------------------
# FONCTIONS DE PREPARATION DES DONNEES
# --------------------------------------------------

def get_time_block(date_time):
    hour = date_time.hour

    if hour < 6:
        return "0001-0559"

    start = hour
    end = hour

    return f"{start:02d}00-{end:02d}59"


def encode_and_predict(input_df):

    encoded_data = encoder.transform(input_df)

    # On ajoute les noms de colonnes attendus par le modèle.
    if hasattr(encoded_data, "toarray"):
        encoded_array = encoded_data.toarray()
    else:
        encoded_array = encoded_data

    feature_names = encoder.get_feature_names_out()

    encoded_df = pd.DataFrame(
        encoded_array,
        columns=feature_names
    )

    prediction = int(model.predict(encoded_df)[0])
    probabilities = model.predict_proba(encoded_df)[0]

    # Retrouver la probabilité de la classe 1.
    class_index = list(model.classes_).index(1)
    delay_probability = float(probabilities[class_index])

    return prediction, delay_probability


# --------------------------------------------------
# ANCIEN ENDPOINT : PREDICTION AVEC 15 VARIABLES
# --------------------------------------------------

@app.post("/predict")
def predict_flight(flight: FlightInput):

    try:
        input_df = pd.DataFrame([flight.model_dump()])

        prediction, delay_probability = encode_and_predict(input_df)

        return {
            "prediction": prediction,
            "result": (
                "Risque de retard d'au moins 15 minutes"
                if prediction == 1
                else "Vol probablement à l'heure"
            ),
            "delay_probability": round(delay_probability, 4),
            "model_source": model_source
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction : {str(e)}"
        )


# --------------------------------------------------
# NOUVEL ENDPOINT : PREDICTION AVEC NUMERO DE VOL
# --------------------------------------------------

@app.post("/predict-by-number")
def predict_by_number(flight: FlightNumberInput):

    if not API_KEY or not API_HOST:
        raise HTTPException(
            status_code=500,
            detail="Clé RapidAPI ou Host introuvable dans le fichier .env"
        )

    flight_number = flight.flight_number.replace(" ", "").upper()

    url = (
        "https://aerodatabox.p.rapidapi.com/"
        f"flights/number/{flight_number}"
    )

    headers = {
        "X-RapidAPI-Key": API_KEY,
        "X-RapidAPI-Host": API_HOST
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=30
        )

        if response.status_code == 204:
            raise HTTPException(
                status_code=404,
                detail="Aucun vol trouvé pour ce numéro."
            )

        response.raise_for_status()

        flights = response.json()

        if not flights:
            raise HTTPException(
                status_code=404,
                detail="Aucune information disponible pour ce vol."
            )

        # On utilise le premier résultat retourné.
        flight_data = flights[0]

        departure = flight_data["departure"]
        arrival = flight_data["arrival"]

        origin = departure["airport"]["iata"]
        destination = arrival["airport"]["iata"]

        # Les heures locales servent aux blocs horaires.
        departure_local = datetime.strptime(
            departure["scheduledTime"]["local"],
            "%Y-%m-%d %H:%M%z"
        )

        arrival_local = datetime.strptime(
            arrival["scheduledTime"]["local"],
            "%Y-%m-%d %H:%M%z"
        )

        # La différence UTC donne la durée réelle planifiée,
        # sans erreur liée aux fuseaux horaires.
        departure_utc = datetime.strptime(
            departure["scheduledTime"]["utc"],
            "%Y-%m-%d %H:%MZ"
        ).replace(tzinfo=timezone.utc)

        arrival_utc = datetime.strptime(
            arrival["scheduledTime"]["utc"],
            "%Y-%m-%d %H:%MZ"
        ).replace(tzinfo=timezone.utc)

        flight_duration = (
            arrival_utc - departure_utc
        ).total_seconds() / 60

        if flight_duration <= 0:
            raise HTTPException(
                status_code=422,
                detail="Durée de vol invalide."
            )

        origin_state = AIRPORT_STATES.get(origin)
        destination_state = AIRPORT_STATES.get(destination)

        origin_state = origin_state if origin_state else "UNKNOWN"
        destination_state = destination_state if destination_state else "UNKNOWN"

        # Distance : AeroDataBox fournit des kilomètres.
        # Le dataset BTS utilise des miles.
        distance_km = flight_data["greatCircleDistance"]["km"]
        distance_miles = distance_km * 0.621371

        # Variables cycliques.
        month = departure_local.month
        day_of_week = departure_local.weekday()

        month_angle = 2 * pi * (month - 1) / 12
        weekday_angle = 2 * pi * day_of_week / 7

        arrival_minutes = (
            arrival_local.hour * 60 + arrival_local.minute
        )

        arrival_angle = 2 * pi * arrival_minutes / 1440

        # Construction des 15 variables.
        input_data = {
            "Origin": origin,
            "Dest": destination,

            "CRSElapsedTime": flight_duration,
            "Distance": distance_miles,

            "OriginState": origin_state,
            "DestState": destination_state,

            "DepTimeBlk": get_time_block(departure_local),
            "ArrTimeBlk": get_time_block(arrival_local),

            "DayofMonth": departure_local.day,

            "Month_sin": sin(month_angle),
            "Month_cos": cos(month_angle),

            "DayOfWeek_sin": sin(weekday_angle),
            "DayOfWeek_cos": cos(weekday_angle),

            "ArrTime_sin": sin(arrival_angle),
            "ArrTime_cos": cos(arrival_angle)
        }

        input_df = pd.DataFrame([input_data])

        prediction, delay_probability = encode_and_predict(input_df)

        return {
            "flight": flight_number,
            "airline": flight_data.get("airline", {}).get("name"),
            "origin": origin,
            "destination": destination,
            "distance_km": round(distance_km, 2),
            "scheduled_duration_minutes": round(flight_duration, 2),
            "prediction": prediction,
            "result": (
                "Risque de retard d'au moins 15 minutes"
                if prediction == 1
                else "Vol probablement à l'heure"
            ),
            "delay_probability": round(delay_probability, 4),
            "model_source": model_source
        }

    except HTTPException:
        raise

    except requests.exceptions.RequestException as e:
        raise HTTPException(
            status_code=502,
            detail=f"Erreur de communication avec AeroDataBox : {str(e)}"
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction : {str(e)}"
        )
