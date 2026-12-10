from xgboost import XGBRegressor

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

def get_tree_models(frequency_train,severity_train):
    
    frequency_model=frequency_distribution_tree(frequency_train)
    severity_model = severity_distribution_tree(severity_train)  

    return frequency_model, severity_model
