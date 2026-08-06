import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
data=pd.read_csv("/home/june/Documents/kafka_demo/titanic.csv")
print(data.columns)
data=data.drop(columns="Name")
data=data.drop(columns="Cabin")
data=data.drop(columns="PassengerId")
data=data.drop(columns="Ticket")
print(data["Fare"].mean())
data["Fare"]=data["Fare"].fillna("32.2042")
data["Age"]=data["Age"].fillna("24")
data["Fare"]=data["Fare"].astype(int)
le=LabelEncoder()
data["Sex"]=le.fit_transform(data["Sex"])
print(data["Survived"].isnull())
data["Embarked"]=data["Embarked"].fillna("Q")
data["Embarked"]=le.fit_transform(data["Embarked"])
data["Age"]=data["Age"].astype(int)
x=data[["Pclass","Sex","Age","SibSp","Parch","Fare","Embarked"]]
y=data["Survived"]
x=x.to_numpy()
y=y.to_numpy()
x_train,x_text,y_train,y_text=train_test_split(x,y,train_size=0.2,random_state=42)
scaler=StandardScaler()
x_train[:,[5]]=scaler.fit_transform(x_train[:,[5]])
x_text[:,[5]]=scaler.transform(x_text[:,[5]])
model=LogisticRegression()
model.fit(x_train,y_train)
y_prediction=model.predict(x_text)
print(y_prediction)
score=accuracy_score(y_text,y_prediction)
print(score)
matrix=confusion_matrix(y_text,y_prediction)
# print(matrix)
# print(classification_report(y_text,y_prediction))




