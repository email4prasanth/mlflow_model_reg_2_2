## src\water_potability.py
- To move prediction allowed Dataframes are in data or spark so instead of .iloc (based on index), the x, y data are defined on the column name.
- add all artifacts like confusion matrix, model.. and introduce infer signature

-Via MLflow UI
Tag: Click on the version (e.g., Version 2) 
→
→ click Add Tag 
→
→ enter key/value (e.g., model_type / RandomForest) 
→
→ Save.

Alias: Click on the version 
→
→ click Add Alias 
→
→ type a name (e.g., champion or staging) 
→
→ Save.

Via MlflowClient (in stage.py or register.py)
Set Alias: client.set_registered_model_alias(name="water_potability_rf", alias="champion", version=3)

Set Tag: client.set_model_version_tag(name="water_potability_rf", version=3, key="author", value="prasanth")

- add from mlflow.tracking import MlflowClient, register model, tag and alias.
- register_source.py for MLflow 2.x , artifact_path is mlflow.sklearn.log_model(name), model_name is mlflow.sklearn.log_model(registered_model_name)
- Deprecated Flow **New  →  staging  →  production →  archived**
- Flow **candidate  →  staging  →  champion  →  archived**