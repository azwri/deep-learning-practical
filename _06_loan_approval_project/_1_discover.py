# %%
from numpy._core.defchararray import index
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

df = pd.read_csv('./data/loan_data.csv')
df.info()

# %%
df.head()
# %%
cols = ['loan_status', 'person_income', 'loan_intent', 'loan_percent_income', 'credit_score']
df[cols]
# %%
df.groupby('loan_status').agg({
    'person_income': ['mean', 'max', 'min'],
    'credit_score': ['mean', 'max', 'min'],
    'loan_percent_income': ['mean', 'max', 'min'],

})

# %%
df.groupby('loan_intent').agg({
    'loan_status': ['mean']
})
# %%
