"""
AI-Driven Dyslexia Detection & Personalized Learning Aid
Flask Web Application
"""
from flask import Flask, render_template, request, jsonify
import pickle, os
import numpy as np

app = Flask(__name__)

def load_models():
    try:
        model    = pickle.load(open('models/dyslexia_model.pkl', 'rb'))
        scaler   = pickle.load(open('models/scaler.pkl', 'rb'))
        features = pickle.load(open('models/features.pkl', 'rb'))
        return model, scaler, features
    except FileNotFoundError:
        return None, None, None

# ── Personalized learning modules ─────────────────────────────────────────────
LEARNING_MODULES = {
    'phonological': {
        'title': '🔤 Phonological Awareness',
        'desc':  'Sound-letter matching exercises to strengthen phoneme recognition.',
        'exercises': [
            'Rhyming word games (cat → bat → hat)',
            'Syllable clapping activities',
            'Onset-rime segmentation tasks',
            'Phoneme blending with picture cards',
        ]
    },
    'reading': {
        'title': '📖 Guided Reading Support',
        'desc':  'Structured literacy techniques with multisensory approach.',
        'exercises': [
            'Colour-coded text overlays (reduce visual stress)',
            'Tracking with a finger or ruler',
            'Repeated reading of familiar texts',
            'Audiobook + text follow-along sessions',
        ]
    },
    'spelling': {
        'title': '✏️ Spelling & Writing Strategies',
        'desc':  'Visual and tactile methods to reinforce correct spelling.',
        'exercises': [
            'Look-Cover-Write-Check method',
            'Tracing letters in sand or raised surfaces',
            'Word family groupings',
            'Spell-check assisted journaling',
        ]
    },
    'memory': {
        'title': '🧠 Working Memory Exercises',
        'desc':  'Games and techniques to strengthen short-term memory retention.',
        'exercises': [
            'Digit span memory games',
            'Story retelling with sequencing cards',
            'Simon Says with instructions',
            'Chunking information into smaller parts',
        ]
    },
    'confidence': {
        'title': '💪 Confidence & Motivation',
        'desc':  'Strategies for educators and therapists to boost self-esteem.',
        'exercises': [
            'Celebrate small daily reading wins',
            'Growth mindset journaling prompts',
            'Peer buddy reading programmes',
            'Technology tools: text-to-speech, dyslexia fonts',
        ]
    }
}

SEVERITY_MODULES = {
    'None':     [],
    'Mild':     ['phonological', 'reading', 'confidence'],
    'Moderate': ['phonological', 'reading', 'spelling', 'memory', 'confidence'],
    'Severe':   ['phonological', 'reading', 'spelling', 'memory', 'confidence'],
}

@app.route('/')
def index():
    has_models = os.path.exists('models/dyslexia_model.pkl')
    has_chart  = os.path.exists('static/analytics.png')
    return render_template('index.html', has_models=has_models, has_chart=has_chart)

@app.route('/screen', methods=['POST'])
def screen():
    model, scaler, features = load_models()
    if model is None:
        return jsonify({'error': 'Model not ready. Run train_model.py first.'})

    d = request.json
    vals = [
        float(d.get('age', 8)),
        float(d.get('reading_speed', 90)),
        float(d.get('spelling_errors', 8)),
        float(d.get('phoneme_score', 65)),
        float(d.get('letter_reversal', 3)),
        float(d.get('reading_comprehension', 60)),
        float(d.get('working_memory', 55)),
        float(d.get('rapid_naming', 50)),
        int(d.get('family_history', 0)),
    ]
    X = scaler.transform([vals])
    pred   = int(model.predict(X)[0])
    proba  = float(model.predict_proba(X)[0][1])

    # Severity
    if pred == 0:
        severity = 'None'
    elif proba < 0.60:
        severity = 'Mild'
    elif proba < 0.80:
        severity = 'Moderate'
    else:
        severity = 'Severe'

    # Build personalised modules
    module_keys = SEVERITY_MODULES[severity]
    modules = [LEARNING_MODULES[k] for k in module_keys]

    # Risk factors
    risk_factors = []
    if vals[1] < 70:   risk_factors.append('Low reading speed')
    if vals[2] > 10:   risk_factors.append('High spelling error rate')
    if vals[3] < 50:   risk_factors.append('Weak phonological awareness')
    if vals[4] > 6:    risk_factors.append('Frequent letter reversals (b/d/p/q)')
    if vals[5] < 50:   risk_factors.append('Low reading comprehension')
    if vals[6] < 45:   risk_factors.append('Working memory challenges')
    if vals[8] == 1:   risk_factors.append('Family history of dyslexia')

    return jsonify({
        'prediction':    pred,
        'probability':   round(proba * 100, 1),
        'severity':      severity,
        'modules':       modules,
        'risk_factors':  risk_factors,
        'recommendation': _recommend(severity, proba)
    })

def _recommend(severity, prob):
    if severity == 'None':
        return "✅ Screening shows no significant indicators of dyslexia. Continue monitoring with regular assessments."
    if severity == 'Mild':
        return "🟡 Mild indicators detected. Early intervention exercises are recommended. Re-screen in 3 months."
    if severity == 'Moderate':
        return "🟠 Moderate dyslexia indicators. Refer to a certified educational psychologist for formal assessment."
    return "🔴 Strong dyslexia indicators. Urgent referral to a specialist is advised. Begin support modules immediately."

if __name__ == '__main__':
    app.run(debug=True, port=5002)
