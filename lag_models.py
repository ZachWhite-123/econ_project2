# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 17:07:26 2026

@author: zachw
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
import matplotlib.pyplot as plt

rain_data = pd.read_csv('sr_rain_data.csv')

rain_data.columns
# sites 
sites = rain_data["site.name"].unique().tolist()


######################################
# How many days do we have with zero Enterococcus?
zero_bac = rain_data[rain_data['Enterococcus..mpn.100mL.'] == 0]

# Investigating if we should remove these days...
# pismo -> 3 days with zero Enterococcus out of 431 days
pismo = rain_data[rain_data['site.name'] == 'Pismo Beach, Ocean']
# avila -> 2 days with zero Enterococcus out of 536 days
avila = rain_data[rain_data['site.name'] == 'Avila Pier']
# sewers -> 2 days with zero Enterococcus out of 357 days
sewers = rain_data[rain_data['site.name'] == 'Sewers']
# SCM -> 1 day with zero Enterococcus out of 518 days
scm = rain_data[rain_data['site.name'] == 'San Luis Creek Mouth']

######################################
mean_enterococcus = np.mean(rain_data['Enterococcus..mpn.100mL.'])
                            
# Are there days with unusual rainfall? What sites had sampling on these days?
extreme_rain = rain_data.sort_values('avg_rainfall', ascending = False)



######################################
# Investigate multicollinearity between rainfall lags 
import seaborn as sns
import matplotlib.pyplot as plt

for site in sites:
    df = rain_data[rain_data['site.name'] == site]

    rainfall_lags = df.iloc[:, 39:49]

    plt.figure(figsize=(10, 8))

    sns.heatmap(rainfall_lags.corr(),
                annot=True,
                cmap='coolwarm',
                vmin=-1,
                vmax=1,
                fmt='.2f')

plt.title(f'Rainfall Lag Correlations - {site}')
plt.tight_layout()
plt.show()
plt.close()

######################################
# Investigate Multicollineraity with VIF
from statsmodels.stats.outliers_influence import variance_inflation_factor

df = rain_data[rain_data['site.name'] == 'Avila Pier']

X = df.iloc[:, 39:49]
X = sm.add_constant(X)

vif_df = pd.DataFrame({
    'variable': X.columns,
    'VIF': [
        variance_inflation_factor(X.values, i)
        for i in range(X.shape[1])
    ]
})

print(vif_df)

######################################
# scatter plots between rainfall lag 1 and Enterococcus..mpn.100mL.

import seaborn as sns
import matplotlib.pyplot as plt

for site in sites:
    df = rain_data[rain_data['site.name'] == site]

    sns.regplot(
        data=df,
        x='avg_rainfall_lag',
        y='Enterococcus..mpn.100mL.',
        line_kws={'color': 'red'},
        ci=None
    )

    plt.xlabel('Avg Rainfall Day Before')
    plt.ylabel('Enterococcus..mpn.100mL.')
    plt.title(site)
    plt.show()


######################################
# add a log of bactreria count variable and remake scatter plots
rain_data['log.Enterococcus..mpn.100mL.'] = np.log(rain_data['Enterococcus..mpn.100mL.'])

for site in sites:
    df = rain_data[rain_data['site.name'] == site]

    sns.regplot(
        data=df,
        x='avg_rainfall_lag',
        y='log.Enterococcus..mpn.100mL.',
        line_kws={'color': 'red'},
        ci=None
    )

    plt.xlabel('Avg Rainfall Day Before')
    plt.ylabel('log.Enterococcus..mpn.100mL.')
    plt.title(site)
    plt.show()
    
    
# MODEL 1: Regressing untransofrmed Enterococcus on average rainfall 

######################################
# function that returns a dictionary containing:
    # model coefs for each variable in the model
    # standard errors for each coeffecient in the model
    # p-value for each coeffecient
    # adjusted R 2
    # BIC
def build_models(df):
    return_dict = {}
    for model in range(0,10):
        running_x = df.iloc[:, 39:(40+model)]
        running_x = sm.add_constant(running_x)
        y = df['Enterococcus..mpn.100mL.']
        #
        running_model = sm.OLS(y, running_x).fit(
            cov_type='HAC',
            cov_kwds={'maxlags': 3},
            use_t=True
            )
        return_dict['model ' + str(model)] = {
            'coeffecients' : running_model.params[:],
            'standard errors' : running_model.bse[:],
            'p-val' : running_model.pvalues,
            'adj-rsquared' : running_model.rsquared_adj,
            'bic' : running_model.bic,
            'n' : len(y)
            }
    return return_dict



##############
# Build models 


output_dict = {}

for site in sites:
    current_site = rain_data[rain_data['site.name'] == site]

    output_dict[site] = build_models(current_site)
    

##############
# Convert dictionary to a dataframe
##############
rows = []

for site, models in output_dict.items():

    for model, attributes in models.items():

        for variable in attributes['coeffecients'].index:

            rows.append({
                'site': site,
                'model': model,
                'variable': variable,
                'coefficient': attributes['coeffecients'][variable],
                'se': attributes['standard errors'][variable],
                'p_value': attributes['p-val'][variable],
                'adj_r2': attributes['adj-rsquared'],
                'bic': attributes['bic'],
                'n': attributes['n']
            })

results_df = pd.DataFrame(rows)

###############
# coeffecient heatmap for model 1
# Select Model 3 and exclude the intercept

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import t

# Select model with all 10 rainfall lags
coef_data = results_df[
    (results_df['model'] == 'model 9') &
    (results_df['variable'] != 'const')
].copy()

# Rescale estimates to represent a 0.1-inch increase
coef_data['coefficient'] *= 0.1
coef_data['se'] *= 0.1

# Calculate 95% confidence intervals
# 10 predictors + 1 intercept
critical_value = t.ppf(0.975, df=coef_data['n'] - 11)

coef_data['lower_ci'] = (
    coef_data['coefficient'] - critical_value * coef_data['se']
)

coef_data['upper_ci'] = (
    coef_data['coefficient'] + critical_value * coef_data['se']
)

# Arrange rainfall lags in chronological order
lag_cols = ['avg_rainfall_lag'] + [
    f'avg_rainfall_lag{i}' for i in range(2, 11)
]

# Create matrices for coefficients and confidence intervals
coef_heatmap = coef_data.pivot(
    index='site',
    columns='variable',
    values='coefficient'
)[lag_cols]

lower_heatmap = coef_data.pivot(
    index='site',
    columns='variable',
    values='lower_ci'
)[lag_cols]

upper_heatmap = coef_data.pivot(
    index='site',
    columns='variable',
    values='upper_ci'
)[lag_cols]

# Rename columns
coef_heatmap.columns = [
    f'Lag {i}' for i in range(1, 11)
]

# Create heatmap
fig, ax = plt.subplots(figsize=(20, 14))

sns.heatmap(
    coef_heatmap,
    annot=False,
    cmap='RdBu',
    center=0,
    linewidths=0.5,
    cbar_kws={
    'label': 'Estimated Change in Enterococcus per 0.1-Inch Increase'
},
    ax=ax
)

# Add coefficients and confidence intervals manually
for i in range(coef_heatmap.shape[0]):
    for j in range(coef_heatmap.shape[1]):

        coef = coef_heatmap.iloc[i, j]
        lower = lower_heatmap.iloc[i, j]
        upper = upper_heatmap.iloc[i, j]

        if not np.isfinite(coef):
            continue

        # Choose text color based on cell background
        mesh = ax.collections[0]
        r, g, b, _ = mesh.cmap(mesh.norm(coef))
        brightness = 0.299*r + 0.587*g + 0.114*b
        text_color = 'white' if brightness < 0.5 else 'black'

        # Coefficient
        ax.text(
            j + 0.5, i + 0.35,
            f'{coef:,.1f}',
            ha='center',
            va='center',
            fontsize=10,
            fontweight='bold',
            color=text_color
        )

        # 95% confidence interval
        ax.text(
            j + 0.5, i + 0.70,
            f'({lower:,.1f}, {upper:,.1f})',
            ha='center',
            va='center',
            fontsize=7,
            color=text_color
        )

plt.title(
    'Estimated Change in Enterococcus Concentration per 0.1-Inch Increase in Rainfall\n'
    'All 10 Rainfall Lags with 95% Confidence Intervals'
)

plt.xlabel('Rainfall Lag Period')
plt.ylabel('Sampling Site')
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

#####################
# Model 2: Regresiing log of enterococcus on average rainfall

# first remove samples with zero enterococcus
rain_data_mod = rain_data[rain_data['Enterococcus..mpn.100mL.'] != 0]

# function that returns a dictionary containing:
    # model coefs for each variable in the model
    # standard errors for each coeffecient in the model
    # p-value for each coeffecient
    # adjusted R 2
    # BIC
def build_models2(df):
    return_dict = {}
    for model in range(0,10):
        running_x = df.iloc[:, 39:(40+model)]
        running_x = sm.add_constant(running_x)
        y = np.log(df['Enterococcus..mpn.100mL.'])
        #
        running_model = sm.OLS(y, running_x).fit()
        return_dict['model ' + str(model)] = {
            'coeffecients' : running_model.params[:],
            'standard errors' : running_model.bse[:],
            'p-val' : running_model.pvalues,
            'adj-rsquared' : running_model.rsquared_adj,
            'bic' : running_model.bic,
            'n' : len(y)
            }
    return return_dict


##############
# Build models 


output_dict = {}

for site in sites:
    current_site = rain_data_mod[rain_data_mod['site.name'] == site]

    output_dict[site] = build_models2(current_site)
    

##############
# Convert dictionary to a dataframe
##############
rows = []

for site, models in output_dict.items():

    for model, attributes in models.items():

        for variable in attributes['coeffecients'].index:

            rows.append({
                'site': site,
                'model': model,
                'variable': variable,
                'coefficient': attributes['coeffecients'][variable],
                'se': attributes['standard errors'][variable],
                'p_value': attributes['p-val'][variable],
                'adj_r2': attributes['adj-rsquared'],
                'bic': attributes['bic'],
                'n': attributes['n']
            })

results_df2 = pd.DataFrame(rows)
    



########################
# Build model but with heteroskedastic - non-correlated standard errors
# MODEL 3

def build_models3(df):
    return_dict = {}
    for model in range(0,10):
        running_x = df.iloc[:, 39:(40+model)]
        running_x = sm.add_constant(running_x)
        y = np.log(df['Enterococcus..mpn.100mL.'])
        #
        running_model = sm.OLS(y, running_x).fit(
            cov_type='HAC',
            cov_kwds={'maxlags': 3},
            use_t=True
        )
        return_dict['model ' + str(model)] = {
            'coeffecients' : running_model.params[:],
            'standard errors' : running_model.bse[:],
            'p-val' : running_model.pvalues,
            'adj-rsquared' : running_model.rsquared_adj,
            'bic' : running_model.bic,
            'n' : len(y)
            }
    return return_dict



output_dict = {}

for site in sites:
    current_site = rain_data_mod[rain_data_mod['site.name'] == site]

    output_dict[site] = build_models3(current_site)
    

##############
# Convert dictionary to a dataframe
##############
rows = []

for site, models in output_dict.items():

    for model, attributes in models.items():

        for variable in attributes['coeffecients'].index:

            rows.append({
                'site': site,
                'model': model,
                'variable': variable,
                'coefficient': attributes['coeffecients'][variable],
                'se': attributes['standard errors'][variable],
                'p_value': attributes['p-val'][variable],
                'adj_r2': attributes['adj-rsquared'],
                'bic': attributes['bic'],
                'n': attributes['n']
            })

results_df3 = pd.DataFrame(rows)
##############

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import t

# Select model with all 10 rainfall lags
coef_data = results_df3[
    (results_df3['model'] == 'model 9') &
    (results_df3['variable'] != 'const')
].copy()

# Calculate 95% confidence intervals for original coefficients
critical_value = t.ppf(0.975, df=coef_data['n'] - 11)

coef_data['lower_ci'] = (
    coef_data['coefficient'] - critical_value * coef_data['se']
)

coef_data['upper_ci'] = (
    coef_data['coefficient'] + critical_value * coef_data['se']
)

# Transform coefficients and confidence intervals
# Percentage change associated with 0.1 inches of rainfall
coef_data['pct_change'] = (
    100 * (np.exp(0.1 * coef_data['coefficient']) - 1)
)

coef_data['lower_pct_ci'] = (
    100 * (np.exp(0.1 * coef_data['lower_ci']) - 1)
)

coef_data['upper_pct_ci'] = (
    100 * (np.exp(0.1 * coef_data['upper_ci']) - 1)
)

# Arrange rainfall lags in chronological order
lag_cols = ['avg_rainfall_lag'] + [
    f'avg_rainfall_lag{i}' for i in range(2, 11)
]

# Create heatmap matrices
coef_heatmap = coef_data.pivot(
    index='site',
    columns='variable',
    values='pct_change'
)[lag_cols]

lower_heatmap = coef_data.pivot(
    index='site',
    columns='variable',
    values='lower_pct_ci'
)[lag_cols]

upper_heatmap = coef_data.pivot(
    index='site',
    columns='variable',
    values='upper_pct_ci'
)[lag_cols]

# Rename columns
coef_heatmap.columns = [
    f'Lag {i}' for i in range(1, 11)
]

# Create heatmap
fig, ax = plt.subplots(figsize=(20, 14))

sns.heatmap(
    coef_heatmap,
    annot=False,
    cmap='RdBu',
    center=0,
    linewidths=0.5,
    cbar_kws={'label': 'Estimated Percentage Change (%)'},
    ax=ax
)

# Add percentage changes and confidence intervals
for i in range(coef_heatmap.shape[0]):
    for j in range(coef_heatmap.shape[1]):

        coef = coef_heatmap.iloc[i, j]
        lower = lower_heatmap.iloc[i, j]
        upper = upper_heatmap.iloc[i, j]

        if not np.isfinite(coef):
            continue

        # Determine text color based on background
        mesh = ax.collections[0]
        r, g, b, _ = mesh.cmap(mesh.norm(coef))
        brightness = 0.299*r + 0.587*g + 0.114*b
        text_color = 'white' if brightness < 0.5 else 'black'

        # Estimated percentage change
        ax.text(
            j + 0.5, i + 0.35,
            f'{coef:.1f}%',
            ha='center',
            va='center',
            fontsize=10,
            fontweight='bold',
            color=text_color
        )

        # 95% confidence interval
        ax.text(
            j + 0.5, i + 0.70,
            f'({lower:.1f}%, {upper:.1f}%)',
            ha='center',
            va='center',
            fontsize=7,
            color=text_color
        )

plt.title(
    'Estimated Percentage Change in Enterococcus Concentration\n'
    'Per 0.1 Inches of Additional Rainfall (95% HAC Confidence Intervals)'
)

plt.xlabel('Rainfall Lag Period')
plt.ylabel('Sampling Site')
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()




########################
# Build model but with heteroskedastic - non-correlated standard errors
# Bin lagged variables together to reduce the effect that measuremnt 
# time randomness has on individual lag coeffecients. 
# MODEL 4
# 1, 2, 3-5, 6-10

# Add the columns
# Cumulative rainfall 3-5 days before sampling
rain_data_mod['rainfall_3_5'] = rain_data_mod[
    ['avg_rainfall_lag3',
     'avg_rainfall_lag4',
     'avg_rainfall_lag5']
].sum(axis=1, min_count=3)

# Cumulative rainfall 6-10 days before sampling
rain_data_mod['rainfall_6_10'] = rain_data_mod[
    ['avg_rainfall_lag6',
     'avg_rainfall_lag7',
     'avg_rainfall_lag8',
     'avg_rainfall_lag9',
     'avg_rainfall_lag10']
].sum(axis=1, min_count=5)



def build_models4(df):

    return_dict = {}
    predictors = [
        'avg_rainfall_lag',
        'avg_rainfall_lag2',
        'rainfall_3_5',
        'rainfall_6_10'
    ]
    # Use the same observations across all four models
    #df = df.dropna(subset=predictors + ['Enterococcus..mpn.100mL.'])
    for model in range(0, 4):

        running_x = df[predictors[:model + 1]]
        running_x = sm.add_constant(running_x)

        y = np.log(df['Enterococcus..mpn.100mL.'])

        running_model = sm.OLS(y, running_x).fit(
            cov_type='HAC',
            cov_kwds={'maxlags': 3},
            use_t=True
        )

        return_dict['model ' + str(model)] = {
            'coeffecients': running_model.params,
            'standard errors': running_model.bse,
            'p-val': running_model.pvalues,
            'adj-rsquared': running_model.rsquared_adj,
            'bic': running_model.bic,
            'n': len(y)
        }

    return return_dict


output_dict = {}

for site in sites:
    current_site = rain_data_mod[rain_data_mod['site.name'] == site]

    output_dict[site] = build_models4(current_site)
    


##############
# Convert dictionary to a dataframe
##############
rows = []

for site, models in output_dict.items():

    for model, attributes in models.items():

        for variable in attributes['coeffecients'].index:

            rows.append({
                'site': site,
                'model': model,
                'variable': variable,
                'coefficient': attributes['coeffecients'][variable],
                'se': attributes['standard errors'][variable],
                'p_value': attributes['p-val'][variable],
                'adj_r2': attributes['adj-rsquared'],
                'bic': attributes['bic'],
                'n': attributes['n']
            })

results_df4 = pd.DataFrame(rows)


####################
rain_data_mod['rainfall_category'] = pd.cut(
    rain_data_mod['avg_rainfall_lag'],
    bins=[-np.inf, 0, 0.25, 0.5, 1, 2, np.inf],
    labels=[
        'No rainfall',
        '0-0.25',
        '0.25-0.5',
        '0.5-1',
        '1-2',
        '2+'
    ]
)

rainfall_counts = pd.crosstab(
    rain_data_mod['site.name'],
    rain_data_mod['rainfall_category']
)

print(rainfall_counts)

plt.figure(figsize=(10, 10))

sns.heatmap(
    rainfall_counts,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title('Number of Samples by Site and Rainfall Intensity')
plt.xlabel('Rainfall Yesterday (Inches)')
plt.ylabel('Sampling Site')
plt.tight_layout()
plt.show()



#########
# coeffecient heat map for model 4 across differnet lags by site
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import t

# Select Model 3 and exclude the intercept
coef_data = results_df4[
    (results_df4['model'] == 'model 3') &
    (results_df4['variable'] != 'const')
].copy()

# Rescale to represent a 0.1-inch increase
coef_data['coefficient'] *= 0.1
coef_data['se'] *= 0.1

# Calculate 95% confidence intervals
# Model 3 has 4 predictors + 1 intercept
critical_value = t.ppf(0.975, df=coef_data['n'] - 5)

coef_data['lower_ci'] = (
    coef_data['coefficient'] - critical_value * coef_data['se']
)

coef_data['upper_ci'] = (
    coef_data['coefficient'] + critical_value * coef_data['se']
)

# Specify column order
lag_cols = [
    'avg_rainfall_lag',
    'avg_rainfall_lag2',
    'rainfall_3_5',
    'rainfall_6_10'
]

# Convert log-scale estimates to percentage changes
coef_data['coefficient'] = 100 * np.expm1(coef_data['coefficient'])
coef_data['lower_ci'] = 100 * np.expm1(coef_data['lower_ci'])
coef_data['upper_ci'] = 100 * np.expm1(coef_data['upper_ci'])

# Create matrices for coefficients and confidence intervals
coef_heatmap = coef_data.pivot(
    index='site', columns='variable', values='coefficient'
)[lag_cols]

lower_heatmap = coef_data.pivot(
    index='site', columns='variable', values='lower_ci'
)[lag_cols]

upper_heatmap = coef_data.pivot(
    index='site', columns='variable', values='upper_ci'
)[lag_cols]

# Rename columns
coef_heatmap.columns = [
    'Yesterday',
    '2 Days Ago',
    '3-5 Days Ago',
    '6-10 Days Ago'
]

# Create heatmap
plt.figure(figsize=(12, 15))

ax = sns.heatmap(
    coef_heatmap,
    annot=False,
    cmap='RdBu',
    linewidths=0.5,
    vmin=-50,
    vmax=50,
    center=0,
    cbar_kws={'label': 'Estimated Coefficient'}
)

# Add coefficients and confidence intervals separately
for i in range(coef_heatmap.shape[0]):
    for j in range(coef_heatmap.shape[1]):

        coef = coef_heatmap.iloc[i, j]
        lower = lower_heatmap.iloc[i, j]
        upper = upper_heatmap.iloc[i, j]

        # Choose readable text color based on cell color
        r, g, b, _ = ax.collections[0].cmap(
            ax.collections[0].norm(coef)
        )

        brightness = 0.299*r + 0.587*g + 0.114*b
        text_color = 'white' if brightness < 0.5 else 'black'

        # Coefficient
        ax.text(
            j + 0.5, i + 0.35,
            f'{coef:.1f}%',
            ha='center', va='center',
            fontsize=11,
            fontweight='bold',
            color=text_color
        )

        # Confidence interval
        ax.text(
            j + 0.5, i + 0.72,
            f'({lower:.1f}%, {upper:.1f}%)',
            ha='center', va='center',
            fontsize=8,
            color=text_color
        )

plt.title(
    'Estimated Percentage Change in Enterococcus Concentration\n'
    'Per 0.1-Inch Increase in Rainfall (95% Confidence Intervals)'
)
plt.xlabel('Rainfall Lag Period')
plt.ylabel('Sampling Site')
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


#########
# MODEL 5
# Rerun model 4 but without days with rainfall over an inch

# edit data to not include samples that had a rain about 1 inch for any of
# the lags

# Identify all 10 individual rainfall lag columns
lag_cols = ['avg_rainfall_lag'] + [
    f'avg_rainfall_lag{i}' for i in range(2, 11)
]

# Remove observations with rainfall above 1 inch in any lag
rain_data_lr = rain_data_mod[
    (rain_data_mod[lag_cols] <= 1.00).all(axis=1)
].copy()


##############
# rerrun model 4 but on dataset with only days below 1 inch of rain
# for any of the days
output_dict = {}

for site in sites:
    current_site = rain_data_lr[rain_data_lr['site.name'] == site]

    output_dict[site] = build_models4(current_site)
    


##############
# Convert dictionary to a dataframe
##############
rows = []

for site, models in output_dict.items():

    for model, attributes in models.items():

        for variable in attributes['coeffecients'].index:

            rows.append({
                'site': site,
                'model': model,
                'variable': variable,
                'coefficient': attributes['coeffecients'][variable],
                'se': attributes['standard errors'][variable],
                'p_value': attributes['p-val'][variable],
                'adj_r2': attributes['adj-rsquared'],
                'bic': attributes['bic'],
                'n': attributes['n']
            })

results_df5 = pd.DataFrame(rows)

###############
# coeffecient heatmap for model 5
# Select Model 3 and exclude the intercept
coef_data = results_df5[
    (results_df5['model'] == 'model 3') &
    (results_df5['variable'] != 'const')
].copy()

# Calculate 95% confidence intervals
# Model 3 has 4 predictors + 1 intercept
critical_value = t.ppf(0.975, df=coef_data['n'] - 5)

coef_data['lower_ci'] = (
    coef_data['coefficient'] - critical_value * coef_data['se']
)

coef_data['upper_ci'] = (
    coef_data['coefficient'] + critical_value * coef_data['se']
)

# Convert log-scale estimates to percentage changes
# Associated with a 0.1-inch increase in rainfall
coef_data['coefficient'] = 100 * np.expm1(
    0.1 * coef_data['coefficient']
)

coef_data['lower_ci'] = 100 * np.expm1(
    0.1 * coef_data['lower_ci']
)

coef_data['upper_ci'] = 100 * np.expm1(
    0.1 * coef_data['upper_ci']
)

# Specify column order
lag_cols = [
    'avg_rainfall_lag',
    'avg_rainfall_lag2',
    'rainfall_3_5',
    'rainfall_6_10'
]

# Create matrices for coefficients and confidence intervals
coef_heatmap = coef_data.pivot(
    index='site', columns='variable', values='coefficient'
)[lag_cols]

lower_heatmap = coef_data.pivot(
    index='site', columns='variable', values='lower_ci'
)[lag_cols]

upper_heatmap = coef_data.pivot(
    index='site', columns='variable', values='upper_ci'
)[lag_cols]

# Rename columns
coef_heatmap.columns = [
    'Yesterday',
    '2 Days Ago',
    '3-5 Days Ago',
    '6-10 Days Ago'
]

# Create heatmap
plt.figure(figsize=(12, 15))

ax = sns.heatmap(
    coef_heatmap,
    annot=False,
    cmap='RdBu',
    linewidths=0.5,
    vmin=-50,
    vmax=50,
    center=0,
    cbar_kws={
    'label': 'Estimated Change in Enterococcus Concentration (%)'
}
)

# Add coefficients and confidence intervals separately
for i in range(coef_heatmap.shape[0]):
    for j in range(coef_heatmap.shape[1]):

        coef = coef_heatmap.iloc[i, j]
        lower = lower_heatmap.iloc[i, j]
        upper = upper_heatmap.iloc[i, j]

        # Choose readable text color based on cell color
        r, g, b, _ = ax.collections[0].cmap(
            ax.collections[0].norm(coef)
        )

        brightness = 0.299*r + 0.587*g + 0.114*b
        text_color = 'white' if brightness < 0.5 else 'black'

        # Coefficient
        ax.text(
            j + 0.5, i + 0.35,
            f'{coef:.1f}%',
            ha='center', va='center',
            fontsize=11,
            fontweight='bold',
            color=text_color
        )

        # Confidence interval
        ax.text(
            j + 0.5, i + 0.72,
            f'({lower:.1f}%, {upper:.1f}%)',
            ha='center', va='center',
            fontsize=8,
            color=text_color
        )

plt.title(
    'Estimated Percentage Change in Enterococcus Concentration\n'
    'Per 0.1-Inch Increase in Rainfall (95% Confidence Intervals)\n'
    'Restricted Sample: No Daily Rainfall Above 1 Inch in Preceding 10 Days'
)
plt.xlabel('Rainfall Lag Period')
plt.ylabel('Sampling Site')
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


###############33
# what is the average collection time?
rain_data['collection.time..America.Los_Angeles.'].value_counts(normalize=True)*100











