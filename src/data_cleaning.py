
"""
Reusable data cleaning utilities for the TeleConnect churn project.
Developed in notebooks/data_cleaning.ipynb.
"""

from __future__ import annotations
import pandas as pd
import numpy as np

def set_to_nan(df, col, condition):
    df = df.copy()
    df.loc[condition, col] = np.nan
    return df

def normalize_text_column(df, column, replacements=None):
    df = df.copy()
    # Only convert values that are present. astype(str) on the whole column
    # turns blanks into the text "nan" on pandas < 3, so fillna() skips them.
    present = df[column].notna()
    values = df[column].astype(object).where(present, np.nan)
    values[present] = values[present].astype(str).str.strip().str.lower()
    if replacements is not None:
        values = values.replace(replacements)
    df[column] = values
    return df

def clean_duplicates(df):
    return df.drop_duplicates(keep="first").reset_index(drop=True)

def clean_age(df, stats=None):
    df = set_to_nan(df,"age",(df["age"]<=0)|(df["age"]>100))
    df["age"]=df["age"].fillna(stats["age_mean"] if stats else df["age"].mean())
    return df

def clean_tenure_months(df, stats=None):
    df = set_to_nan(df,"tenure_months",(df["tenure_months"]<0)|(df["tenure_months"]==500))
    df["tenure_months"]=df["tenure_months"].fillna(stats["tenure_months_median"] if stats else df["tenure_months"].median())
    return df

def clean_monthly_charges(df, stats=None):
    df=set_to_nan(df,"monthly_charges",(df["monthly_charges"]<0)|(df["monthly_charges"]==9999)|(df["monthly_charges"]==5000))
    df["monthly_charges"]=df["monthly_charges"].fillna(stats["monthly_charges_median"] if stats else df["monthly_charges"].median())
    return df

def clean_total_charges(df, stats=None):
    df=df.copy()
    df["total_charges"]=df["total_charges"].fillna(stats["total_charges_median"] if stats else df["total_charges"].median())
    return df

def clean_avg_monthly_gb_used(df, stats=None):
    df=set_to_nan(df,"avg_monthly_gb_used",df["avg_monthly_gb_used"]<0)
    df["avg_monthly_gb_used"]=df["avg_monthly_gb_used"].fillna(stats["avg_monthly_gb_used_median"] if stats else df["avg_monthly_gb_used"].median())
    return df

def clean_num_support_tickets(df, stats=None):
    df=set_to_nan(df,"num_support_tickets",(df["num_support_tickets"]<0)|(df["num_support_tickets"]==500))
    df["num_support_tickets"]=df["num_support_tickets"].fillna(stats["num_support_tickets_mean"] if stats else df["num_support_tickets"].mean())
    return df

def clean_avg_monthly_minutes(df, stats=None):
    df=df.copy()
    df["avg_monthly_minutes"]=df["avg_monthly_minutes"].fillna(stats["avg_monthly_minutes_mean"] if stats else df["avg_monthly_minutes"].mean())
    return df

def clean_satisfaction_score(df, stats=None):
    df=set_to_nan(df,"satisfaction_score",(df["satisfaction_score"]<0)|(df["satisfaction_score"]==99))
    df["satisfaction_score"]=df["satisfaction_score"].clip(upper=10)
    df["satisfaction_score"]=df["satisfaction_score"].fillna(stats["satisfaction_score_median"] if stats else df["satisfaction_score"].median())
    return df

def clean_gender(df):
    df=normalize_text_column(df,"gender",{'m':'Male','male':'Male','f':'Female','female':'Female','other':'Other'})
    df["gender"]=df["gender"].fillna("Unknown")
    return df

def clean_internet_service(df):
    df=normalize_text_column(df,"internet_service",{'dsl':'DSL','fiber':'Fiber optic','fiber optic':'Fiber optic','no':'No'})
    df["internet_service"]=df["internet_service"].fillna("Unknown")
    return df

def clean_phone_service(df):
    return normalize_text_column(df,"phone_service",{'y':'Yes','yes':'Yes','n':'No','no':'No'})

def clean_payment_method(df, stats=None):
    replacements = {
        'credit card': 'Credit Card',
        'cc': 'Credit Card',
        'bank transfer': 'Bank Transfer',
        'bt': 'Bank Transfer',
        'electronic check': 'Electronic Check',
        'mailed check': 'Mailed Check',
    }
    df = normalize_text_column(df, 'payment_method', replacements)
    df["payment_method"] = df["payment_method"].fillna(stats["payment_method_mode"] if stats else df["payment_method"].mode()[0])
    return df

def clean_dataset(df,stats=None):
    df=clean_duplicates(df)
    for fn in (clean_age,clean_tenure_months,clean_monthly_charges,clean_total_charges,
               clean_avg_monthly_gb_used,clean_num_support_tickets,clean_avg_monthly_minutes,
               clean_satisfaction_score):
        df=fn(df,stats)
    df=clean_gender(df)
    df=clean_internet_service(df)
    df=clean_phone_service(df)
    df=clean_payment_method(df,stats)
    return df

def engineer_ratio_features(df):
    df=df.copy()
    df["tickets_per_tenure"]=df["num_support_tickets"]/(df["tenure_months"]+1)
    return df

def engineer_risky_segment(df):
    df=df.copy()
    df["risky_segment"]=(
        (df["contract_type"]=="Month-to-month") &
        (df["satisfaction_score"]<=5)
    ).astype(int)
    return df

if __name__=="__main__":
    df=pd.read_csv("data/test_datafile.csv")  # python -m src.data_cleaning
    df=clean_dataset(df)
    df=engineer_ratio_features(df)
    df=engineer_risky_segment(df)
    print(df.shape)
    print(df.isnull().sum())
