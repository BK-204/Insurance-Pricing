## SUMMARY
In this project, French vehicle insurance data is analyzed. This project utilizes both a generalized linear model and an XGBoosted tree model.

After the models are obtained, a Monte-Carlo simulation is ran to observe the probability of a year having a given outcome.


## DATA
The data can be obtained as data frames in Python via

fetch_openml(data_id=41214, as_frame=True).frame\
fetch_openml(data_id=41215, as_frame=True).frame

where the first line contains data concerning the number of claims filed, and the second line provides the data on the value of the claims. The title of the columns are as follows:

IDpol - The ID of the policy holder. This links the two files together.\
ClaimNb - The number of claims filed.\
Exposure - The duration of the insurance.\
Area - Region of residence.\
VehPower - Vehicle power.\
VehAge - Age of the vehicle.\
DrivAge - Driver's age.\
BonusMalus - Rating system of the drivers. 50 is the best, and 100 is the worst.\
VehBrand - Brand of the vehicle.\
Density - Population density.
Region - A more specific version of Area.\
ClaimAmount - Value of a claim.


## MODELLING

## MONTE CARLO SIMULATIONS
