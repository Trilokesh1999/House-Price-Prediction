#importing the dependencies 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics

#importing the dataset

dataset=pd.read_csv(r"C:\Users\Trilogesh\Desktop\House Price Prediction\BostonHousing.csv")

#analysing the dataset

print(dataset.shape)
print(dataset.head())
print(dataset.tail())
print(dataset.isnull().sum())
print(dataset.info())
print(dataset.describe())


#understanding the correlation between the variables and plotting a heatmap to understand 

correlation=dataset.corr()

plt.figure(figsize=(10,10))
sns.heatmap(correlation,cbar=True,square=True,fmt='.1f',annot=True,annot_kws={'size':8},cmap='Blues')
plt.show()

#Spliting the data into target and features

x=dataset.drop(columns='price',axis=1)
y=dataset['price']

print(x)
print(y)

#spliting the data into training and test data

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=1)

print(x.shape,x_train.shape,x_test.shape)


#training the model with the training data 

model=XGBRegressor()
model.fit(x_train,y_train)

#evaluating and checking accuracy of the model on training dataset

x_train_predcition=model.predict(x_train)
score_1=metrics.r2_score(y_train,x_train_predcition) #R squared error
score_2=metrics.mean_absolute_error(y_train,x_train_predcition) #mean absolute error

print("R squared error: ", score_1)
print("Mean absolute error: ",score_2)

plt.scatter(y_train,x_train_predcition, color='blue')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual price Vs Predicted price")
plt.show()


#evaluating and checking accuracy of the model on test data


x_test_prediction=model.predict(x_test)
score_3=metrics.r2_score(y_test,x_test_prediction)
score_4=metrics.mean_absolute_error(y_test,x_test_prediction)

print("R squared error on test data: ", score_3)
print("Mean absolute error on test data: ",score_4)


plt.scatter(y_test,x_test_prediction,color='green')
plt.xlabel("Actual prices")
plt.ylabel("Predcited Price")
plt.title("Acutal Price vs Predicted Price")
plt.show()

#creating a function for predicting for the user input

def predicting(data):
    data_num=np.asarray(data)
    data_transform=data_num.reshape(1,-1)
    prediction=model.predict(data_transform)
    return prediction


crim=float(input("crim--> "))
zn=float(input("zn--> "))
indus=float(input("indus--> "))
chas=float(input("chas--> "))
nox=float(input("nox--> "))
rm=float(input("rm--> "))
age=float(input("age--> "))
dis=float(input("dis--> "))
rad=float(input("rad--> "))
tax=float(input("tax--> "))
ptratio=float(input("ptratio--> "))
b=float(input("b--> "))
lstat=float(input("lstat--> "))

n=(crim,zn,indus,chas,nox,rm,age,dis,rad,tax,ptratio,b,lstat)

print("Estimation Price of the house",predicting(n))


