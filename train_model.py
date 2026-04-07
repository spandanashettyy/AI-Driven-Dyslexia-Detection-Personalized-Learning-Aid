"""
AI-Driven Dyslexia Detection - ML Training Pipeline
=====================================================
Trains classification model + generates analytics charts
"""
import os, warnings, pickle
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc, f1_score)

os.makedirs('static', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("=" * 60)
print("AI-DRIVEN DYSLEXIA DETECTION – TRAINING PIPELINE")
print("=" * 60)

# ── 1. LOAD ────────────────────────────────────────────────────────────────
df = pd.read_csv('data/dyslexia_data.csv')
print(f"\n[1] Loaded {len(df)} records | Positive rate: {df['dyslexia'].mean():.1%}")

FEATURES = ['age', 'reading_speed_wpm', 'spelling_errors', 'phoneme_score',
            'letter_reversal_count', 'reading_comprehension',
            'working_memory_score', 'rapid_naming_score', 'family_history']

X = df[FEATURES]
y = df['dyslexia']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_train)
X_te = scaler.transform(X_test)

# ── 2. TRAIN ───────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=150, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, random_state=42),
    'SVM':                 SVC(probability=True, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_tr, y_train)
    pred   = model.predict(X_te)
    proba  = model.predict_proba(X_te)[:, 1]
    acc    = accuracy_score(y_test, pred)
    f1     = f1_score(y_test, pred)
    cv     = cross_val_score(model, scaler.transform(X), y, cv=StratifiedKFold(5), scoring='accuracy').mean()
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)
    results[name] = {'acc': acc, 'f1': f1, 'cv': cv, 'auc': roc_auc,
                     'model': model, 'pred': pred, 'proba': proba,
                     'fpr': fpr, 'tpr': tpr}
    print(f"  {name:25s} | Acc={acc:.3f}  F1={f1:.3f}  AUC={roc_auc:.3f}  CV={cv:.3f}")

best_name = max(results, key=lambda k: results[k]['auc'])
best      = results[best_name]
print(f"\n[2] Best Model: {best_name} | AUC={best['auc']:.3f} | Acc={best['acc']:.1%}")
print("\nClassification Report:")
print(classification_report(y_test, best['pred'], target_names=['No Dyslexia', 'Dyslexia']))

# ── 3. SAVE ────────────────────────────────────────────────────────────────
pickle.dump(best['model'], open('models/dyslexia_model.pkl', 'wb'))
pickle.dump(scaler,        open('models/scaler.pkl', 'wb'))
pickle.dump(FEATURES,      open('models/features.pkl', 'wb'))
print("\n[3] Models saved to /models/")

# ── 4. VISUALISATIONS ─────────────────────────────────────────────────────
sns.set_style('whitegrid')

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Dyslexia Detection – Model Analytics Dashboard',
             fontsize=16, fontweight='bold')

# 4a. Class distribution
counts = df['dyslexia'].value_counts()
axes[0,0].pie(counts, labels=['No Dyslexia', 'Dyslexia'],
              colors=['#4facfe', '#f5576c'], autopct='%1.1f%%',
              startangle=90, wedgeprops={'edgecolor':'white','linewidth':2})
axes[0,0].set_title('Class Distribution')

# 4b. ROC curves
for name, res in results.items():
    axes[0,1].plot(res['fpr'], res['tpr'], label=f"{name} (AUC={res['auc']:.2f})", lw=1.8)
axes[0,1].plot([0,1],[0,1],'k--',lw=1)
axes[0,1].set_title('ROC Curves – All Models')
axes[0,1].set_xlabel('False Positive Rate')
axes[0,1].set_ylabel('True Positive Rate')
axes[0,1].legend(fontsize=7.5)

# 4c. Feature importance
rf_model = results['Random Forest']['model']
fi = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values()
fi.plot(kind='barh', ax=axes[0,2], color='#667eea')
axes[0,2].set_title('Feature Importance (Random Forest)')
axes[0,2].set_xlabel('Importance')

# 4d. Confusion matrix (best model)
cm = confusion_matrix(y_test, best['pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=['No Dyslexia','Dyslexia'],
            yticklabels=['No Dyslexia','Dyslexia'], ax=axes[1,0])
axes[1,0].set_title(f'Confusion Matrix – {best_name}')
axes[1,0].set_xlabel('Predicted')
axes[1,0].set_ylabel('Actual')

# 4e. Spelling errors distribution by class
for label, colour in [(0,'#4facfe'), (1,'#f5576c')]:
    subset = df[df['dyslexia'] == label]['spelling_errors']
    axes[1,1].hist(subset, bins=20, alpha=0.65, color=colour,
                   label='No Dyslexia' if label==0 else 'Dyslexia')
axes[1,1].set_title('Spelling Errors Distribution')
axes[1,1].set_xlabel('Errors per 100 words')
axes[1,1].set_ylabel('Count')
axes[1,1].legend()

# 4f. Model comparison bar chart
names_short = [n.replace(' ','\n') for n in results.keys()]
accs = [results[n]['acc'] for n in results]
aucs = [results[n]['auc'] for n in results]
x = np.arange(len(names_short))
w = 0.35
axes[1,2].bar(x - w/2, accs, w, label='Accuracy', color='#4facfe')
axes[1,2].bar(x + w/2, aucs, w, label='AUC', color='#f5576c')
axes[1,2].set_xticks(x); axes[1,2].set_xticklabels(names_short, fontsize=8)
axes[1,2].set_ylim(0, 1.1)
axes[1,2].set_title('Model Comparison')
axes[1,2].legend()
axes[1,2].axhline(0.85, color='gray', ls='--', lw=1)

plt.tight_layout()
plt.savefig('static/analytics.png', dpi=130, bbox_inches='tight')
plt.close()
print("[4] Analytics dashboard saved → static/analytics.png")

# 4g. Severity distribution
fig2, ax = plt.subplots(figsize=(8, 5))
sev_counts = df[df['dyslexia']==1]['severity'].value_counts()
colours = {'Mild':'#ffd32a', 'Moderate':'#ff9f43', 'Severe':'#f5576c'}
bars = ax.bar(sev_counts.index, sev_counts.values,
              color=[colours[s] for s in sev_counts.index], width=0.5, edgecolor='white')
for bar, val in zip(bars, sev_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            str(val), ha='center', fontweight='bold')
ax.set_title('Dyslexia Severity Distribution', fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Children')
plt.tight_layout()
plt.savefig('static/severity.png', dpi=130, bbox_inches='tight')
plt.close()
print("[4b] Severity chart saved → static/severity.png")

print("\n✅ Training complete! Run app.py to launch the dashboard.\n")
