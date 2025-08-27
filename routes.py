# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 15:54:16 2025

@author: freez
"""


#Flask Routes for the Movie Recommendation Study


from flask import request, jsonify, send_from_directory
import uuid
import logging
import os

logger = logging.getLogger(__name__)

def register_routes(app, model):
    """Register all Flask routes"""

    from utils import make_json_serializable, save_study_response

    # --- helper: accept both list-of-dicts and list-of-pairs ------------------
    def _coerce_user_ratings(ratings):
        out = []
        if not isinstance(ratings, list):
            return out
        for r in ratings:
            try:
                if isinstance(r, dict) and "title" in r and "rating" in r:
                    out.append((str(r["title"]), float(r["rating"])))
                elif isinstance(r, (list, tuple)) and len(r) >= 2:
                    out.append((str(r[0]), float(r[1])))
            except Exception:
                continue
        return out

    @app.route('/')
    def serve_frontend():
        return send_from_directory('.', 'index.html')

    @app.route('/api/health', methods=['GET'])
    def health_check():
        return jsonify({'status': 'healthy', 'model_trained': bool(getattr(model, 'is_trained', False))})

    @app.route('/api/movies/search', methods=['GET'])
    def search_movies():
        search_term = request.args.get('q', '')
        try:
            movies = model.get_available_movies(search_term)
            return jsonify({"success": True, "movies": movies})
        except Exception as e:
            logger.error(f"Error searching movies: {str(e)}")
            return jsonify({"success": False, "error": "Error searching movies"}), 500

    # ----------------- unified recommendations endpoint -----------------------
    @app.route('/api/recommendations', methods=['POST'])
    def get_recommendations():
        try:
            data = request.json or {}
            ratings_raw = data.get('ratings')
            if ratings_raw is None:
                return jsonify({
                    'success': False,
                    'error': 'Invalid request. Expected "ratings".'
                }), 400

            user_ratings = _coerce_user_ratings(ratings_raw)
            if not user_ratings:
                return jsonify({"success": False, "error": "No valid ratings provided"}), 400

            n = int(data.get('n', 5))
            recs = model.get_recommendations(user_ratings, n=n)
            recs = make_json_serializable(recs)

            return jsonify({
                "success": True,
                "recommendations": recs,
                "input_ratings": ratings_raw
            })

        except Exception as e:
            logger.error(f"Error generating recommendations: {str(e)}")
            return jsonify({"success": False, "error": "Error generating recommendations"}), 500

    # --------------- study endpoint: same shape, plus user_id ------------------
    @app.route('/api/study/recommendations', methods=['POST'])
    def get_study_recommendations():
        try:
            data = request.json or {}
            ratings_raw = data.get('ratings')
            if ratings_raw is None:
                return jsonify({'success': False, 'error': 'Invalid request. Expected "ratings".'}), 400
    
            user_id = data.get('user_id') or str(uuid.uuid4())
            user_ratings = _coerce_user_ratings(ratings_raw)
            if not user_ratings:
                return jsonify({"success": False, "error": "No valid ratings provided"}), 400
    
            # ✅ Use the study-aware generator
            recs = model.get_recommendations_for_study(user_ratings, n=5)
    
            # ✅ Normalize keys so frontend never explodes
            def _normalize(rec):
                rec.setdefault('predicted_score', None)      # always present from base recs
                rec.setdefault('predicted_rating', None)     # keep None; don’t fake a 1–5 rating
                rec.setdefault('uplift', None)
                rec.setdefault('adjusted_uplift', None)
                rec.setdefault('is_decoy', bool(rec.get('is_decoy', False)))
                rec.setdefault('explanation_type', rec.get('explanation_type', 'none'))
                rec.setdefault('explanation', rec.get('explanation', None))
                return rec
    
            recs = [ _normalize(r) for r in recs ]
            recs = make_json_serializable(recs)
    
            return jsonify({"success": True, "recommendations": recs, "user_id": user_id, "input_ratings": ratings_raw})
        except Exception as e:
            logger.error(f"Error generating study recommendations: {str(e)}")
            return jsonify({"success": False, "error": "Error generating study recommendations"}), 500

    @app.route('/api/study/response', methods=['POST'])
    def submit_study_response():
        try:
            data = request.json
            if not data:
                return jsonify({"success": False, "error": "No data provided"}), 400

            required_fields = [
                'user_id',
                'movie_title',
                'explanation_type',
                'helpfulness_rating',
                'recommendation_rating',
                'trust_rating'
            ]
            missing = [f for f in required_fields if f not in data]
            if missing:
                return jsonify({"success": False, "error": f"Missing required field(s): {', '.join(missing)}"}), 400

            for field in ['helpfulness_rating', 'recommendation_rating', 'trust_rating']:
                val = data[field]
                if not isinstance(val, (int, float)) or val < 1 or val > 5:
                    return jsonify({"success": False, "error": f"{field.replace('_',' ').capitalize()} must be between 1 and 5"}), 400

            success = save_study_response(
                user_id=data['user_id'],
                movie_title=data['movie_title'],
                explanation_type=data['explanation_type'],
                helpfulness_rating=data['helpfulness_rating'],
                recommendation_rating=data['recommendation_rating'],
                trust_rating=data['trust_rating'],
                is_decoy=data.get('is_decoy', False),
                predicted_rating=data.get('predicted_rating'),
                genre_similarity=data.get('genre_similarity'),
                input_movies=data.get('input_movies')
            )

            if success:
                return jsonify({"success": True, "message": "Response saved successfully"})
            else:
                return jsonify({"success": False, "error": "Failed to save response"}), 500

        except Exception as e:
            logger.error(f"Error saving study response: {str(e)}")
            return jsonify({"success": False, "error": "Unexpected error saving response"}), 500

    @app.route('/api/train', methods=['POST'])
    def train_model():
        try:
            data = request.json or {}
            data_dir = data.get('data_dir', 'data/100kDataset')
            model.load_and_train_model(data_dir)
            return jsonify({"success": True, "message": "Model trained successfully"})
        except Exception as e:
            logger.error(f"Error training model: {str(e)}")
            return jsonify({"success": False, "error": "Error training model"}), 500