import statsmodels.api as sm
import numpy as np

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


def get_glm_models(frequency_train,severity_train):
    
    frequency_model=frequency_distribution_glm(frequency_train)
    severity_model = severity_distribution_glm(severity_train)  

    return frequency_model, severity_model