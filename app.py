import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder

model= tf.keras.models.load_model('model.h5')

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender= pickle.load(file)

with open('one_hot_encoder_geo.pkl','rb') as file:
    one_hot_encoder_geo= pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler= pickle.load(file)

# streamlit interface

st.title('Customer Churn Prediction')

# user input
age= st.slider('AGE',18, 100)
balance= st.number_input('Balance')
credit_score= st.number_input('Credit_Score')
Estimated_salary= st.number_input('Esstimated_salary')
tenure= st.slider('Tenure', 0, 10)
num_of_products= st.slider('Number of products', 1,4)
has_cr_card= st.selectbox('Has Credit Card',[0,1])
is_active_member= st.selectbox('Is active memeber',[0,1])
geography= st.selectbox('Geography',one_hot_encoder_geo.categories_[0])
gender= st.selectbox('Gender',label_encoder_gender.classes_)

# input data
input_data= pd.DataFrame({'CreditScore':[credit_score], 'Gender':[label_encoder_gender.transform([gender])[0]],
                          'Age':[age], 'Tenure':[tenure], 'Balance':[balance], 'NumOfProducts':[num_of_products],
                          'HasCrCard':[has_cr_card],'IsActiveMember':[is_active_member],'EstimatedSalary':[Estimated_salary]})

geo_encoded= one_hot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df= pd.DataFrame(geo_encoded,columns= one_hot_encoder_geo.get_feature_names_out(['Geography']))

input_data= pd.concat([input_data.reset_index(drop=True), geo_encoded_df],axis= 1)

input_data_scaled= scaler.transform(input_data)

prediction= model.predict(input_data_scaled)
prediction_proba= prediction[0][0]

st.write(f'Churn Probabality:{prediction_proba}')

if prediction_proba>0.5:
    st.write('the customer is likely to churn')
else:
    st.write('the customer is not likely to churn')