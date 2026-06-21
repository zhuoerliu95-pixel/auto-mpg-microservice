
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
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
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Auto MPG Prediction Microservice</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: linear-gradient(135deg, #e8f0ff, #f7f9fc);
                margin: 0;
                padding: 0;
            }

            .container {
                max-width: 800px;
                margin: 50px auto;
                background: white;
                padding: 35px;
                border-radius: 16px;
                box-shadow: 0 8px 25px rgba(0, 0, 0, 0.12);
            }

            h1 {
                text-align: center;
                color: #1f3c88;
                margin-bottom: 10px;
            }

            .subtitle {
                text-align: center;
                color: #555;
                margin-bottom: 30px;
                line-height: 1.5;
            }

            .grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 18px;
            }

            label {
                font-weight: bold;
                color: #333;
                display: block;
                margin-bottom: 6px;
            }

            input {
                width: 100%;
                padding: 10px;
                border: 1px solid #ccc;
                border-radius: 8px;
                font-size: 15px;
            }

            button {
                margin-top: 25px;
                width: 100%;
                padding: 14px;
                background: #1f3c88;
                color: white;
                border: none;
                border-radius: 10px;
                font-size: 17px;
                cursor: pointer;
            }

            button:hover {
                background: #162d66;
            }

            .result {
                margin-top: 25px;
                padding: 20px;
                background: #f1f6ff;
                border-left: 5px solid #1f3c88;
                border-radius: 8px;
                display: none;
            }

            .links {
                margin-top: 25px;
                text-align: center;
                font-size: 14px;
            }

            .links a {
                color: #1f3c88;
                text-decoration: none;
                margin: 0 10px;
            }

            .note {
                margin-top: 25px;
                color: #666;
                font-size: 14px;
                line-height: 1.5;
            }
        </style>
    </head>

    <body>
        <div class="container">
            <h1>Auto MPG Prediction Microservice</h1>
            <p class="subtitle">
                This microservice uses a regression model from a previous PyTorch assignment
                to predict a car's miles per gallon based on vehicle features.
            </p>

            <div class="grid">
                <div>
                    <label>Cylinders</label>
                    <input id="cylinders" type="number" value="4">
                </div>

                <div>
                    <label>Displacement</label>
                    <input id="displacement" type="number" value="140.0">
                </div>

                <div>
                    <label>Horsepower</label>
                    <input id="horsepower" type="number" value="90.0">
                </div>

                <div>
                    <label>Weight</label>
                    <input id="weight" type="number" value="2264.0">
                </div>

                <div>
                    <label>Acceleration</label>
                    <input id="acceleration" type="number" value="15.5">
                </div>

                <div>
                    <label>Model Year</label>
                    <input id="model_year" type="number" value="76">
                </div>

                <div>
                    <label>Origin</label>
                    <input id="origin" type="number" value="1">
                </div>
            </div>

            <button onclick="predictMPG()">Predict MPG</button>

            <div id="result" class="result"></div>

            <div class="links">
                <a href="/predict">Browser-friendly prediction example</a>
                |
                <a href="/docs">API documentation</a>
            </div>

            <p class="note">
                Note: This page is a simple browser interface for the microservice.
                The model can also be invoked through the POST /predict API endpoint.
            </p>
        </div>

        <script>
            async function predictMPG() {
                const inputData = {
                    cylinders: parseInt(document.getElementById("cylinders").value),
                    displacement: parseFloat(document.getElementById("displacement").value),
                    horsepower: parseFloat(document.getElementById("horsepower").value),
                    weight: parseFloat(document.getElementById("weight").value),
                    acceleration: parseFloat(document.getElementById("acceleration").value),
                    model_year: parseInt(document.getElementById("model_year").value),
                    origin: parseInt(document.getElementById("origin").value)
                };

                const response = await fetch("/predict", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(inputData)
                });

                const data = await response.json();

                const resultDiv = document.getElementById("result");
                resultDiv.style.display = "block";

                resultDiv.innerHTML = `
                    <h3>Prediction Result</h3>
                    <p><strong>Predicted MPG:</strong> ${data.predicted_mpg}</p>
                    <p><strong>Message:</strong> ${data.message}</p>
                `;
            }
        </script>
    </body>
    </html>
    """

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
