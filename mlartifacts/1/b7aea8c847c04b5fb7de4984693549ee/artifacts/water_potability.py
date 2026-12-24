# data collction
import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split
import pickle
from sklearn.ensemble import RandomForestClassifier
import json
from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score
from sklearn.model_selection import RandomizedSearchCV

def read_params(params_file_path:str) -> dict:
    try:
        with open(params_file_path) as file:
             params = yaml.safe_load(file)
        return params
    except Exception as e:
            print(f"Error in reading params:{e}")

def split_data(data: pd.DataFrame,test_size:float) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
       return train_test_split(data,test_size=test_size, random_state=22)
    except Exception as e:
            print(f"Error in spliting data:{e}")

def save_data(data:pd.DataFrame, path:str):
    try:
         data.to_csv(path)
    except Exception as e:
                print(f"Error in saving data:{e}")
          
def missing_mean_value(data: pd.DataFrame) -> pd.DataFrame:
    try:
        for column in data:
            mean_value = data[column].mean()
            if data[column].isnull().any():
                data[column] = data[column].fillna(mean_value)
        return data
            
    except Exception as e:
        print(f"Error in missing mean value:{e}")

# RandomizedSearchCV object
def hyper_para_folds( 
          n_estimators:list,
          max_depth:list) -> RandomizedSearchCV:
    try:
        clf = RandomForestClassifier(random_state=20)

        # Hyperparameters
        param_grid = {
            "n_estimators": n_estimators,
            "max_depth": max_depth
        }
        # Random Search
        random_search = RandomizedSearchCV(
            estimator=clf,
            param_distributions=param_grid,
            cv=5, # cross validation
            scoring="f1",
            n_jobs=-1,
            verbose=1
        )
        return random_search
    except Exception as e:
        print(f"Error in hyper parameter foldings: {e}")        

def store_model(model: RandomForestClassifier, model_path:str):
    if model is None:
        raise ValueError("Refusing to save a None model")
    with open(model_path,"wb") as file:
        pickle.dump(model,file)

def calulate_metrics(y_test, y_pred,n_estimators,test_size,max_depth,model_best):
    metrics = {
        'f1-score' : f1_score(y_test, y_pred),
        'acc-score' : accuracy_score(y_test, y_pred),
        'recall-score': recall_score(y_test, y_pred), 
        'prec-score': precision_score(y_test, y_pred)
    }
    params = {
         'n_estimators': n_estimators,
         'test_size' : test_size,
         'max_depth' : max_depth,
         'best_n_estimators': model_best.get_params().get('n_estimators'),
         'best_max_depth': model_best.get_params().get('max_depth')
    }
    for key,value in metrics.items():
        mlflow.log_metric(key, value)
    for key, value in params.items():
        mlflow.log_param(key, value)
    return metrics, params


import mlflow
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("hyper_log_combinations")

from sklearn.metrics import confusion_matrix
import seaborn as sns
from matplotlib import pyplot as plt
from mlflow.models import infer_signature

def main():
    data_file_path = r"data\water_potability.csv"
    params_file_path = "./params.yaml"
    raw_data_file_path = "./data/raw"
    processed_data_path = "./data/processed"
    params_data_path = "params.yaml"
    model_path = "model.pkl"
    metrics_path = "metrics.json"
    try:
        # load data
        data = pd.read_csv(data_file_path)
        params = read_params(params_file_path)
        test_size = params["data_collection"]["test_size"]
        max_depth = params["model_building"]["max_depth"] # Added
        train_data, test_data =  split_data(data,test_size)
        # create raw data path to store
        os.makedirs(raw_data_file_path,exist_ok=True)
        save_data(train_data, os.path.join(raw_data_file_path, "train_raw_data.csv"))
        save_data(test_data, os.path.join(raw_data_file_path, "test_raw_data.csv"))
        train_raw_data = pd.read_csv(os.path.join(raw_data_file_path, "train_raw_data.csv"))
        test_raw_data = pd.read_csv(os.path.join(raw_data_file_path, "test_raw_data.csv"))
        train_processed_data = missing_mean_value(train_raw_data)
        test_processed_data = missing_mean_value(test_raw_data)
        # create processed data path
        os.makedirs(processed_data_path,exist_ok=True)
        save_data(train_processed_data, os.path.join(processed_data_path,"train_processed_data.csv"))
        save_data(test_processed_data, os.path.join(processed_data_path,"test_processed_data.csv"))
        params = read_params(params_data_path)
        n_estimators = params["model_building"]["n_estimators"]
        train_processed_data_path = r"./data/processed/train_processed_data.csv" # path
        train_processed_data = pd.read_csv(train_processed_data_path)
        x_train = train_processed_data.drop(columns=["Potability"],axis=1)
        y_train = train_processed_data["Potability"]
        
        with mlflow.start_run(run_name="RF_Tunning") as parent_run:
            random_search = hyper_para_folds(n_estimators,max_depth)
            random_search.fit(x_train, y_train)
            for i in range(len(random_search.cv_results_['params'])):
                 with mlflow.start_run(run_name= f"Combination+{i+1}", nested=True) as child_run:
                      mlflow.log_param("params", random_search.cv_results_['params'][i])
                      mlflow.log_param("mean_test_score",random_search.cv_results_['mean_test_score'][i] )

            model_best = random_search.best_estimator_
            print("Best Parameters:", random_search.best_params_)
            print("Best F1 Score:", random_search.best_score_)
            store_model(model_best, model_path)
            test_model_data_path = r"./data/processed/test_processed_data.csv"
            test_model_data = pd.read_csv(test_model_data_path)
            x_test = test_model_data.drop(columns=["Potability"],axis=1)
            y_test = test_model_data["Potability"]
            y_pred = pickle.load(open(model_path, "rb")).predict(x_test)

            # store the metrics
            metrics, params = calulate_metrics(y_test, y_pred,n_estimators,test_size, max_depth,model_best)
            with open(metrics_path, "w") as file: 
                json.dump({"metrics": metrics, "params": params}, file, indent=4)

            # Store confusion matrics
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(5,5))
            sns.heatmap(cm, annot=True)
            plt.xlabel("predicted value")
            plt.ylabel("Actual value")
            plt.title("Confusion Matrics")
            plt.savefig("confusion_matrics.png")
            mlflow.log_artifact("confusion_matrics.png")
            # Infer Signature
            sig = infer_signature(x_test,model_best.predict(x_test))
            # Store model
            mlflow.sklearn.log_model(
                sk_model= model_best,
                name="random_forest_model",
                skops_trusted_types=["sklearn.tree._tree.Tree"],
                signature=sig
            )

            # Store py file
            mlflow.log_artifact(__file__)

            # Infer Signature
            sig = infer_signature(x_test,random_search.best_estimator_(x_test))
            # Store dataset
            train_df = mlflow.data.from_pandas(train_processed_data)
            test_df = mlflow.data.from_pandas(test_processed_data)
            mlflow.log_input(train_df)
            mlflow.log_input(test_df)

            mlflow.set_tag("author", "prasanth")
            mlflow.set_tag("model","rf")

    except Exception as e:
        print(f"Error in hyper logging:{e}")
if __name__ == "__main__":
    main()