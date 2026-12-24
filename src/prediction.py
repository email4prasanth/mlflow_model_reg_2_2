import mlflow
import pandas as pd
mlflow.set_tracking_uri("http://localhost:5000")

source_run_id = "d73f9074e34741c9baf15df5f694e933"
artifact_path = "random_forest_model" # mlflow.sklearn.log_model(name)
model_name = "water_potaility_rf" # mlflow.sklearn.log_model(registered_model_name)
# Register the model
model_uri = f"runs:/{source_run_id}/{artifact_path}"

data = pd.DataFrame({
    'ph': 7.0,
    'Hardness': 204.890455,
    'Solids': 20791.318981,
    'Chloramines': 7.300212,
    'Sulfate': 368.516441,
    'Conductivity': 564.308654,
    'Organic_carbon': 10.379783,
    'Trihalomethanes': 86.99097,
    'Turbidity': 2.963135,
}, index=[0])

# Option A: Load via Alias (Recommended)
model_uri = "models:/water_potaility_rf@champion"

# Option B: Load via Version
# model_uri = "models:/water_potaility_rf/3"

loaded_model = mlflow.pyfunc.load_model(model_uri)

# Predict
prediction = loaded_model.predict(data)
print("Prediction:", prediction)