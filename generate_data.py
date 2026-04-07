"""Generate synthetic dyslexia screening dataset for children."""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 600

# Features based on known dyslexia indicators
reading_speed     = np.random.normal(95, 25, n).clip(20, 200)     # words per min
spelling_errors   = np.random.normal(8, 4, n).clip(0, 30)         # errors per 100 words
phoneme_score     = np.random.normal(65, 18, n).clip(10, 100)     # phonological awareness
letter_reversal   = np.random.normal(4, 2.5, n).clip(0, 15)       # b/d/p/q confusions
reading_comprehension = np.random.normal(60, 18, n).clip(10, 100)
working_memory    = np.random.normal(55, 15, n).clip(10, 100)
rapid_naming      = np.random.normal(50, 15, n).clip(10, 100)     # RAN score
age               = np.random.randint(5, 15, n)
family_history    = np.random.choice([0, 1], n, p=[0.70, 0.30])

# Dyslexia risk score (higher = more likely)
risk = (
    (100 - reading_speed) * 0.15
    + spelling_errors * 1.5
    + (100 - phoneme_score) * 0.12
    + letter_reversal * 2.0
    + (100 - reading_comprehension) * 0.10
    + (100 - working_memory) * 0.08
    + (100 - rapid_naming) * 0.10
    + family_history * 10
    + np.random.normal(0, 5, n)
)

# Label: dyslexia if risk > 55
dyslexia = (risk > 55).astype(int)

# Severity
def severity(row):
    if row['dyslexia'] == 0:
        return 'None'
    r = row['risk_score']
    if r < 65: return 'Mild'
    if r < 80: return 'Moderate'
    return 'Severe'

df = pd.DataFrame({
    'child_id':             range(1, n+1),
    'age':                  age,
    'reading_speed_wpm':    reading_speed.round(1),
    'spelling_errors':      spelling_errors.round(1),
    'phoneme_score':        phoneme_score.round(1),
    'letter_reversal_count':letter_reversal.round(1),
    'reading_comprehension':reading_comprehension.round(1),
    'working_memory_score': working_memory.round(1),
    'rapid_naming_score':   rapid_naming.round(1),
    'family_history':       family_history,
    'risk_score':           risk.round(2),
    'dyslexia':             dyslexia
})
df['severity'] = df.apply(severity, axis=1)

import os; os.makedirs('data', exist_ok=True)
df.to_csv('data/dyslexia_data.csv', index=False)
print(f"Dataset saved — {len(df)} children")
print(f"Dyslexia positive: {dyslexia.sum()} ({dyslexia.mean():.1%})")
print(df.head())
