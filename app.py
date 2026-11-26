import pandas as pd
import seaborn as sns
import mlflow
import optuna
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier,AdaBoostClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
data=pd.read_csv('data1.csv')
x_train,x_test,y_train,y_test=train_test_split(data.drop(columns=['class']),data['class'],test_size=0.2,random_state=42)
def ObjectiveFunction(trial):
    model_name=trial.suggest_categorical('model',['GradientBoostingClassifier',"RandomForestClassifier","AdaBoostClassifier"])
    if model_name=='GradientBoostingClassifier':
        model=GradientBoostingClassifier(
            n_estimators=trial.suggest_categorical('n_estimators',[100,200,300]),
            learning_rate=trial.suggest_float('lr',.001,1),
            max_depth=trial.suggest_int('max_depth',3,6),
            random_state=42
        )
    elif model_name=="RandomForestClassifier":
           model=RandomForestClassifier(
        n_estimators=trial.suggest_categorical('n_estimator',[100,300,500]),
        max_depth=trial.suggest_int('max_depth',1,5),
        random_state=42
    )
    elif model_name=="AdaBoostClassifier":
           model=AdaBoostClassifier(
        n_estimators=trial.suggest_categorical('n_estimator',[100,300,500]),
        learning_rate=trial.suggest_float('lr',.001,1),
        random_state=42
    )    

    else:
          model=xgb.XGBoostClassifier(
            n_estimators=trial.suggest_int("xgb_n_estimators", 100, 500),
            max_depth=trial.suggest_int("xgb_max_depth", 3, 10),
            learning_rate=trial.suggest_float("xgb_learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("xgb_subsample", 0.6, 1.0),
            eval_metric="logloss",
            random_state=42    
          )

    model.fit(x_train,y_train)
    y_pred=model.predict(x_test)
    accuracy_score1=accuracy_score(y_test,y_pred)
    return accuracy_score1      

study = optuna.create_study(direction="maximize")
# Optimization
study.optimize(ObjectiveFunction,n_trials=100)

print("Best Parameters:", study.best_params)
print("Best Accuracy:", study.best_value)
