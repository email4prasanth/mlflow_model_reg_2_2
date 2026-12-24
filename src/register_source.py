import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()

source_run_id = "d73f9074e34741c9baf15df5f694e933"
artifact_path = "random_forest_model" # mlflow.sklearn.log_model(name)
model_name = "water_potaility_rf" # mlflow.sklearn.log_model(registered_model_name)
# Register the model
model_uri = f"runs:/{source_run_id}/{artifact_path}"
reg = mlflow.register_model(model_uri, model_name)

# Add Tag
client.set_model_version_tag(
    name= model_name,
    version= reg.version,
    key="model_type",
    value="RandomForest"
)
# Add alias
client.set_registered_model_alias(
    name=model_name,
    alias="candidate", # can use 'staging', 'production', 'latest', etc.
    version=reg.version
)
print(f"Alias 'candidate' set to version {reg.version}")