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

The idea used to calculate the expected cost of insurance is obtained via
$$\mathbb{E}[\text{insurance cost}] = \mathbb{E}[\text{number of claims filed in a year}] \times \mathbb{E}[\text{value of a claim} \rvert \text{given a claim is filed}].$$
The first term on the right can be calculated using the data in the frequency data frame, whereas the second term can be calculated using the data in the severity data frame.


### DATA PREPARATION

For the sake of dealing with outliers, the top 1% of claim values were neglected. Since the 1% made up roughly 38% of the total costs, every other claim had its value multiplied by a factor of 1/(1-0.38).

Training the models involved splitting the data into a training portion (80%) and a testing portion (20%). Each IDpol was either in the training splits of both the frequency and severity data, or in the testing split for both.


### GENERALIZED LINEAR MODELS

#### FREQUENCY DATA
#### SEVERITY DATA

### XGBOOSTED TREE MODELS

#### FREQUENCY DATA
#### SEVERITY DATA

## MONTE CARLO SIMULATIONS
