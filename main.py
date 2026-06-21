
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import pandas as pd
import joblib

app = FastAPI(title="Auto MPG Prediction Microservice")

# Define input format
class CarInput(BaseModel):
    cylinders: int
    displacement: float
    horsepower: float
    weight: float
    acceleration: float
    model_year: int
    origin: int

# Define output format
class PredictionOutput(BaseModel):
    predicted_mpg: float
    message: str

# Define the same PyTorch model structure
class MPGModel(nn.Module):
    def __init__(self, input_dim):
        super(MPGModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)

# Load saved model and preprocessing objects
checkpoint = torch.load("mpg_model.pth", map_location=torch.device("cpu"))
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

model = MPGModel(input_dim=checkpoint["input_dim"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

@app.get("/predict")
def predict_example():
    example_car = CarInput(
        cylinders=4,
        displacement=140.0,
        horsepower=90.0,
        weight=2264.0,
        acceleration=15.5,
        model_year=76,
        origin=1
    )
    result = predict_mpg(example_car)
    return {
        "note": "This is a default browser-friendly example prediction. For custom input, use POST /predict or the /docs page.",
        "example_input": {
            "cylinders": 4,
            "displacement": 140.0,
            "horsepower": 90.0,
            "weight": 2264.0,
            "acceleration": 15.5,
            "model_year": 76,
            "origin": 1
        },
        "result": result
    }
@app.get("/")
def home():
    return {
        "message": "Auto MPG Prediction Microservice is running. Use POST /predict to get a prediction."
    }

@app.post("/predict", response_model=PredictionOutput)
def predict_mpg(car: CarInput):
    # Create a dataframe with all expected feature columns
    input_data = {
        "cylinders": car.cylinders,
        "displacement": car.displacement,
        "horsepower": car.horsepower,
        "weight": car.weight,
        "acceleration": car.acceleration,
        "model_year": car.model_year,
        "origin_1": 0,
        "origin_2": 0,
        "origin_3": 0
    }

    # Set the correct origin dummy variable
    origin_column = f"origin_{car.origin}"
    if origin_column in input_data:
        input_data[origin_column] = 1

    # Convert to dataframe in the same column order used during training
    input_df = pd.DataFrame([input_data])
    input_df = input_df[feature_columns]

    # Standardize input
    input_scaled = scaler.transform(input_df)

    # Convert to tensor
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    # Make prediction
    with torch.no_grad():
        prediction = model(input_tensor).item()

    return {
        "predicted_mpg": round(prediction, 2),
        "message": "Prediction successful"
    }
