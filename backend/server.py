"""
Quantum Gene Therapy API Server
"""

from flask import Flask, jsonify, request
try:
    from flask_cors import CORS
    HAS_CORS = True
except ImportError:
    HAS_CORS = False
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from quantum_engine import run_full_simulation, DISEASE_PROFILES

app = Flask(__name__)
if HAS_CORS:
    CORS(app)

@app.after_request
def add_cors(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    return response


@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    return jsonify({
        'diseases': list(DISEASE_PROFILES.keys()),
        'profiles': {k: {
            'target_gene': v['target_gene'],
            'chromosome': v['chromosome'],
            'pathogenicity': v['pathogenicity']
        } for k, v in DISEASE_PROFILES.items()}
    })


@app.route('/api/simulate', methods=['POST'])
def simulate():
    data = request.get_json()
    
    patient_id = data.get('patient_id', 'PT-0001')
    disease = data.get('disease', 'BRCA1_Mutation')
    custom_sequence = data.get('custom_sequence', None)
    n_cells = min(int(data.get('n_cells', 100)), 500)
    
    if disease not in DISEASE_PROFILES and not custom_sequence:
        return jsonify({'error': 'Invalid disease profile'}), 400
    
    try:
        result = run_full_simulation(
            patient_id=patient_id,
            disease=disease,
            custom_sequence=custom_sequence,
            n_cells=n_cells
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'operational', 'version': '1.0.0'})


if __name__ == '__main__':
    app.run(debug=True, port=5050)
