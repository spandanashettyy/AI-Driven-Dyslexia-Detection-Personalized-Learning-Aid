# AI-Driven Dyslexia Detection & Personalized Learning Aid

ML classification system to detect dyslexia in children and recommend personalized learning modules.

## Features
- Dyslexia screening based on 9 cognitive & literacy indicators
- Multi-model comparison: Logistic Regression, Random Forest, Gradient Boosting, SVM
- Severity classification: Mild / Moderate / Severe
- Personalized learning modules for educators and therapists
- Risk factor identification for early intervention
- Analytics dashboard with ROC curves, confusion matrix, feature importance

## Tech Stack
- **ML**: Python, scikit-learn, Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Web**: Flask, HTML5, CSS3, JavaScript

## Setup & Run
```bash
pip install -r requirements.txt
python generate_data.py     # Create 600-child dataset
python train_model.py       # Train models + generate charts
python app.py               # Launch web app at http://localhost:5002
```

## Screening Indicators
| Feature | Description |
|---|---|
| Reading Speed | Words per minute |
| Spelling Errors | Errors per 100 words |
| Phoneme Score | Phonological awareness test |
| Letter Reversals | b/d/p/q confusion count |
| Reading Comprehension | Passage comprehension score |
| Working Memory | Short-term memory score |
| Rapid Naming (RAN) | Colour/object naming speed |
| Family History | Hereditary risk factor |

## Disclaimer
For educational/screening purposes only. Not a substitute for clinical assessment.
