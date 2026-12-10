#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 20 08:08:20 2026

@author: brock
"""

import glm_models, tree_models

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn

from scipy.stats import gamma

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

import statsmodels.api as sm


    
def glm(frequency,severity):
    
    
    
    
    #print(frequency.head())
    #print(severity.head())
    
    frequency = pd.get_dummies(frequency, drop_first=True, dtype=int)
    severity = pd.get_dummies(severity, drop_first=True, dtype=int)
    
    
    ids = pd.Index(frequency['IDpol'])
    
    
    train_ids, test_ids = train_test_split(ids,test_size=0.2,random_state=42)
    
    frequency_train = frequency[frequency['IDpol'].isin(train_ids)]
    frequency_test = frequency[frequency['IDpol'].isin(test_ids)]
    frequency_test = sm.add_constant(frequency_test, has_constant='add')

    severity_train = severity[severity['IDpol'].isin(train_ids)]
    severity_test = severity[severity['IDpol'].isin(test_ids)]
    severity_test = sm.add_constant(severity_test, has_constant='add')
    
    frequency_model, severity_model = glm_models.get_glm_models(frequency_train,severity_train)
    frequency_pred = frequency_model.predict(frequency_test.drop(columns=['ClaimNb', 'Exposure', 'IDpol']), offset=np.log(frequency_test['Exposure']))
    severity_pred = severity_model.predict(severity_test.drop(columns=['ClaimAmount', 'IDpol', 'ClaimNb', 'Exposure']))

    
    print('with the glm:')
    
    print(sum(frequency_test['ClaimNb'])/sum(frequency_test['ClaimNb']))
    print(sum(frequency_pred)/sum(frequency_test['ClaimNb']))
    
    print(sum(severity_test['ClaimAmount'])/sum(severity_test['ClaimAmount']))
    print(sum(severity_pred)/sum(severity_test['ClaimAmount']))


    
def decision_tree(frequency,severity):
    

    
    
    
    #print(frequency.head())
    #print(severity.head())
    
    
    
    
    ids = pd.Index(frequency['IDpol'])
    
    
    train_ids, test_ids = train_test_split(ids,test_size=0.2,random_state=42)
    
    frequency_train = frequency[frequency['IDpol'].isin(train_ids)]
    frequency_test = frequency[frequency['IDpol'].isin(test_ids)]

    severity_train = severity[severity['IDpol'].isin(train_ids)]
    severity_test = severity[severity['IDpol'].isin(test_ids)]
    
    frequency_model,severity_model = tree_models.get_tree_models(frequency_train,severity_train)

    frequency_pred = frequency_model.predict(frequency_test.drop(columns=['ClaimNb', 'Exposure', 'IDpol']))
    
    severity_pred = severity_model.predict(severity_test.drop(columns=['ClaimAmount', 'IDpol', 'ClaimNb', 'Exposure']))
    

    
    print('with the tree:')
    
    print(sum(frequency_test['ClaimNb'])/sum(frequency_test['ClaimNb']))
    print(sum(frequency_pred*frequency_test['Exposure'])/sum(frequency_test['ClaimNb']))
    
    print(sum(severity_test['ClaimAmount'])/sum(severity_test['ClaimAmount']))
    print(sum(severity_pred)/sum(severity_test['ClaimAmount']))

    

def monte_carlo_xgboosted(frequency,severity):
    
    ids = pd.Index(frequency['IDpol'])
    
    
    train_ids, test_ids = train_test_split(ids,test_size=0.2,random_state=42)
    
    frequency_train = frequency[frequency['IDpol'].isin(train_ids)]
    severity_train = severity[severity['IDpol'].isin(train_ids)]
    
    frequency_model, severity_model = tree_models.get_tree_models(frequency_train,severity_train)
    

    
    severity_var = np.var(severity['ClaimAmount'])
    means=[]
    
    rng = np.random.default_rng()
    
    N=1000
    for n in range(N):
    
        boot_frequency = frequency.sample(frac=1, replace=True)
        
        frequency_pred = frequency_model.predict(boot_frequency.drop(columns=['ClaimNb', 'Exposure', 'IDpol']))
        severity_pred = severity_model.predict(boot_frequency.drop(columns=['ClaimNb', 'Exposure', 'IDpol']))

        for m in range(len(frequency_pred)):
            if (frequency_pred[m]<0):
                frequency_pred[m]=0
        
        possible_counts = np.random.poisson(frequency_pred) 


        claim_means = np.repeat(severity_pred,possible_counts)       
        
        total=0
        for claim_mean in claim_means:
            shape = claim_mean**2/severity_var
            scale = severity_var/claim_mean

            total+=rng.gamma(shape=shape, scale=scale)
        
        
        means.append(total/len(frequency))
        
        print(n)
        
    plt.hist(means,edgecolor='black')
    plt.xlabel('Average Policy Price (Eur)')
    plt.gca().yaxis.get_major_locator().set_params(integer=True)
    plt.savefig('average_price_xgb.pdf')
    
    ci_lower, ci_upper = np.percentile(means, [2.5, 97.5])
    print('after {0} simulations:'.format(N))
    print('95% CI: [{0}, {1}]'.format(ci_lower, ci_upper))
    print('mean: {0}'.format(np.mean(means)))
    print('std: {0}'.format(np.std(means)))
    print('min: {0}'.format(np.min(means)))
    print('max: {0}'.format(np.max(means)))
    
   
def monte_carlo_glm(frequency,severity):
    
    frequency = pd.get_dummies(frequency, drop_first=True, dtype=int)
    severity = pd.get_dummies(severity, drop_first=True, dtype=int)
    
    
    ids = pd.Index(frequency['IDpol'])
    
    
    train_ids, test_ids = train_test_split(ids,test_size=0.2,random_state=42)
    
    frequency_train = frequency[frequency['IDpol'].isin(train_ids)]

    severity_train = severity[severity['IDpol'].isin(train_ids)]
    
    frequency_model, severity_model = glm_models.get_glm_models(frequency_train,severity_train)
    
    

    
    severity_var = np.var(severity['ClaimAmount'])
    means=[]
    
    rng = np.random.default_rng()
    
    N=10
    for n in range(N):
    
        boot_frequency = frequency.sample(frac=1, replace=True)
        boot_frequency = sm.add_constant(boot_frequency, has_constant='add')
        
        frequency_pred = frequency_model.predict(boot_frequency.drop(columns=['ClaimNb', 'Exposure', 'IDpol']), offset=np.zeros(len(boot_frequency)))
        severity_pred = severity_model.predict(boot_frequency.drop(columns=['ClaimNb', 'Exposure', 'IDpol']))
        frequency_pred=frequency_pred.to_numpy()
        severity_pred=severity_pred.to_numpy()
        

        
        for m in range(len(frequency_pred)):
            if (frequency_pred[m]<0):
                frequency_pred[m]=0
        

        possible_counts = np.random.poisson(frequency_pred) 


        claim_means = np.repeat(severity_pred,possible_counts)       
        
        total=0
        for claim_mean in claim_means:
            shape = claim_mean**2/severity_var
            scale = severity_var/claim_mean

            total+=rng.gamma(shape=shape, scale=scale)
        
        
        means.append(total/len(frequency))
        
        print(n)
        
    plt.hist(means,edgecolor='black')
    plt.xlabel('Average Policy Price (Eur)')
    plt.gca().yaxis.get_major_locator().set_params(integer=True)
    plt.savefig('average_price_glm.pdf')
    
    ci_lower, ci_upper = np.percentile(means, [2.5, 97.5])
    print('after {0} simulations:'.format(N))
    print('95% CI: [{0}, {1}]'.format(ci_lower, ci_upper))
    print('mean: {0}'.format(np.mean(means)))
    print('std: {0}'.format(np.std(means)))
    print('min: {0}'.format(np.min(means)))
    print('max: {0}'.format(np.max(means)))
  
    

def main():
    frequency = fetch_openml(data_id=41214, as_frame=True).frame
    severity = fetch_openml(data_id=41215, as_frame=True).frame
    
    
    upper_severity = severity[severity['ClaimAmount'] > severity['ClaimAmount'].quantile(0.99)]
    upper_percentage=sum(upper_severity['ClaimAmount'])/sum(severity['ClaimAmount'])
    
    
    severity['ClaimAmount'] = severity['ClaimAmount']/(1-upper_percentage)

    
    severity = severity[severity['ClaimAmount'] < severity['ClaimAmount'].quantile(0.99)]

    severity = severity.merge(frequency,on='IDpol',how='left')
    
    
    frequency = pd.get_dummies(frequency, drop_first=True, dtype=int)
    severity = pd.get_dummies(severity, drop_first=True, dtype=int)
    
    
    #monte_carlo_xgboosted(frequency, severity)
    monte_carlo_glm(frequency, severity)
    
    #glm(frequency,severity)
    #decision_tree(frequency,severity)
    
    
    
    
    
    
    

main()

'''
def severity_distribution_glm(df):



    X = df.drop(columns=['ClaimAmount', 'IDpol', 'ClaimNb', 'Exposure'])
    X = sm.add_constant(X)
    y = df['ClaimAmount']
    
    model = sm.GLM(y,X,family=sm.families.Gamma(link=sm.families.links.Log()))

    return model.fit()
    
def frequency_distribution_glm(df):

    #df = df[df['ClaimNb'] < 5]
    #df = df[df['Exposure'] <= 1]
    
    X = df.drop(columns=['ClaimNb', 'Exposure', 'IDpol'])
    X = sm.add_constant(X)
    y = df['ClaimNb']
    exposure = df['Exposure']
    #X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    model = sm.GLM(y, X, family=sm.families.Poisson(),offset=np.log(exposure))
    
    #y_pred = model.fit().predict(X)

    
    return model.fit()
'''


'''
def get_tree_models(frequency,severity):
    ids = pd.Index(frequency['IDpol'])
    
    severity = severity.merge(frequency,on='IDpol',how='left')
    
    
    train_ids, test_ids = train_test_split(ids,test_size=0.2)
    
    frequency_train = frequency[frequency['IDpol'].isin(train_ids)]
    frequency_test = frequency[frequency['IDpol'].isin(test_ids)]

    severity_train = severity[severity['IDpol'].isin(train_ids)]
    severity_test = severity[severity['IDpol'].isin(test_ids)]
    
    frequency_model=frequency_distribution_tree(frequency_train)
    severity_model = severity_distribution_tree(severity_train)  

    return frequency_model, severity_model
'''
'''
def get_glm_models(frequency,severity):
    ids = pd.Index(frequency['IDpol'])
    
    severity = severity.merge(frequency,on='IDpol',how='left')
    
    
    train_ids, test_ids = train_test_split(ids,test_size=0.2)
    
    frequency_train = frequency[frequency['IDpol'].isin(train_ids)]
    frequency_test = frequency[frequency['IDpol'].isin(test_ids)]

    severity_train = severity[severity['IDpol'].isin(train_ids)]
    severity_test = severity[severity['IDpol'].isin(test_ids)]
    
    frequency_model=frequency_distribution_glm(frequency_train)
    severity_model = severity_distribution_glm(severity_train)  

    return frequency_model, severity_model
'''

'''
def frequency_distribution_tree(df):
        
    #df = df[df['ClaimNb'] < 5]
    #df = df[df['Exposure'] <= 1]
    
    X = df.drop(columns=['ClaimNb', 'Exposure', 'IDpol'])
    y = df['ClaimNb'] / df['Exposure']
    exposure = df['Exposure']

    

    model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.02)
    return model.fit(X,y,sample_weight=exposure)

def severity_distribution_tree(df):


    X = df.drop(columns=['ClaimAmount', 'IDpol', 'ClaimNb', 'Exposure'])
    y = df['ClaimAmount']
    
    model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.02)

    return model.fit(X,y)
'''

