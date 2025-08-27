import pandas as pd
import numpy as np
import os
from surprise import Dataset, Reader, SVD
from xgboost import XGBRanker
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import entropy
from sklearn.metrics.pairwise import cosine_similarity
import logging
import shap
import lime.lime_tabular as llt
import random
import openai

logger = logging.getLogger(__name__)
class MovieRecommendationModel:
    def __init__(self):
        self.model = None
        self.user_factors_df = None
        self.movie_features_df = None
        self.title_to_movie_id = None
        self.movie_id_to_title = None
        self.ratings_df = None
        self.one_hot_genre_columns = None
        self.original_X_columns = None
        self.N_FACTORS_SVD = 50
        self.median_year = None
        self.global_avg_movie_rating = None
        self.shap_background = None  # Store background for SHAP
        self.lime_explainer = None   # Store LIME explainer
        self.is_trained = False
        self.X_train_ref = None      # Keep X_train for LIME tuning and diagnostics
        self.shap_explainer = None   # Cache SHAP TreeExplainer

    def load_and_train_model(self, data_dir="data/100kDataset"):
        try:
            logger.info("Loading data.")
            movies_csv_path = os.path.join(data_dir, 'movies.csv')
            ratings_csv_path = os.path.join(data_dir, 'ratings.csv')
            if not os.path.exists(movies_csv_path) or not os.path.exists(ratings_csv_path):
                raise FileNotFoundError(f"Data files not found in {data_dir}")
    
            movies_df = pd.read_csv(movies_csv_path)
            ratings_df = pd.read_csv(ratings_csv_path)
    
            # Drop extremely sparse movies 
            movie_rating_counts = ratings_df.groupby('movieId')['rating'].count().rename('movie_num_ratings').reset_index()
            cutoff_list = movie_rating_counts.loc[movie_rating_counts['movie_num_ratings'] < 5, 'movieId'].tolist()
            if len(cutoff_list):
                movies_df = movies_df[~movies_df['movieId'].isin(cutoff_list)].reset_index(drop=True)
                ratings_df = ratings_df[~ratings_df['movieId'].isin(cutoff_list)].reset_index(drop=True)
    
            # Shuffle split (by user) 
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            train_idx, test_idx = next(gss.split(ratings_df, groups=ratings_df['userId']))
            ratings_train = ratings_df.iloc[train_idx].copy()
            ratings_test  = ratings_df.iloc[test_idx].copy()
    
            # Train-only global stats
            self.global_avg_movie_rating = float(ratings_train['rating'].mean())
    
            # Movie feature engineering 
            logger.info("Engineering movie features (train-only stats).")
            movies_df['num_genres'] = movies_df['genres'].apply(lambda x: 0 if x == '(no genres listed)' else len(str(x).split('|')))
            movies_df['year'] = pd.to_numeric(movies_df['title'].str.extract(r'\((\d{4})\)')[0], errors='coerce')
            self.median_year = float(movies_df['year'].median())
            movies_df['year'] = movies_df['year'].fillna(self.median_year)
    
            movies_df['is_old_movie'] = (movies_df['year'] < 1990).astype(int)
            movies_df['is_recent_movie'] = (movies_df['year'] > 2015).astype(int)
    
            # Decade encoding
            movies_df['decade'] = ((movies_df['year'] // 10) * 10).astype(int)
            decade_dummies = pd.get_dummies(movies_df['decade'], prefix='decade', dtype=int)
            movies_df = pd.concat([movies_df, decade_dummies], axis=1)
            one_hot_decade_columns = decade_dummies.columns.tolist()
    
            # Movie stats (from train only)
            train_movie_mean = ratings_train.groupby('movieId')['rating'].mean()
            train_movie_count = ratings_train.groupby('movieId')['rating'].count()
            movies_df['avg_rating'] = movies_df['movieId'].map(train_movie_mean).fillna(self.global_avg_movie_rating)
            movies_df['num_ratings'] = movies_df['movieId'].map(train_movie_count).fillna(0).astype(int)
    
            # Genre popularity (from train only)
            tmp = ratings_train.merge(movies_df[['movieId', 'genres']], on='movieId', how='left')
            tmp['genres_list'] = tmp['genres'].fillna('(no genres listed)').str.split('|')
            genre_avg = tmp.explode('genres_list').groupby('genres_list')['rating'].mean().to_dict()
    
            def genre_popularity(genres_str):
                if not isinstance(genres_str, str) or genres_str == '(no genres listed)':
                    return self.global_avg_movie_rating
                vals = [genre_avg[g] for g in genres_str.split('|') if g in genre_avg]
                return np.mean(vals) if vals else self.global_avg_movie_rating
    
            movies_df['movie_genre_avg_popularity'] = movies_df['genres'].apply(genre_popularity)
    
            # Genre encoding
            genres_dummies = movies_df['genres'].str.get_dummies(sep='|')
            genres_dummies.columns = [f"genre_{c.replace(' ', '_').replace('-', '_')}" for c in genres_dummies.columns]
            self.one_hot_genre_columns = genres_dummies.columns.tolist()
            movies_df = pd.concat([movies_df, genres_dummies], axis=1)
    
            # Surprise SVD factors (from train only)
            logger.info("Training SVD on train users/items.")
            df_svd = ratings_train.merge(movies_df[['movieId', 'title']], on='movieId', how='left')
            reader = Reader(rating_scale=(0.5, 5.0))
            surprise_data = Dataset.load_from_df(df_svd[['userId', 'movieId', 'rating']], reader)
            trainset_svd = surprise_data.build_full_trainset()
    
            svd_model = SVD(n_factors=self.N_FACTORS_SVD, n_epochs=20, random_state=42, verbose=False)
            svd_model.fit(trainset_svd)
    
            # Extract user factors (from train only)
            user_factors_list = []
            for inner_uid in trainset_svd.all_users():
                raw_uid = trainset_svd.to_raw_uid(inner_uid)
                user_factors_list.append([raw_uid] + svd_model.pu[inner_uid].tolist())
            self.user_factors_df = pd.DataFrame(
                user_factors_list,
                columns=['userId'] + [f'uf_svd_{i}' for i in range(self.N_FACTORS_SVD)]
            ).set_index('userId')
    
            # Extract item factors ((from train only)
            item_factors_list = []
            for inner_iid in trainset_svd.all_items():
                raw_iid = trainset_svd.to_raw_iid(inner_iid)
                item_factors_list.append([raw_iid] + svd_model.qi[inner_iid].tolist())
            item_factors_df = pd.DataFrame(
                item_factors_list,
                columns=['movieId'] + [f'if_svd_{i}' for i in range(self.N_FACTORS_SVD)]
            ).set_index('movieId')
    
            # User features (from train only)
            logger.info("Engineering user features (train-only).")
            user_stats = ratings_train.groupby('userId')['rating'].agg(['mean', 'count']).rename(
                columns={'mean': 'user_avg_rating', 'count': 'user_num_ratings'}
            )
            user_movie_years = ratings_train.merge(movies_df[['movieId', 'year']], on='movieId', how='left')
            user_newness_pref = user_movie_years.groupby('userId')['year'].mean().rename('user_newness_pref')
    
            # user genre diversity
            ugr = ratings_train[['userId', 'movieId']].merge(
                movies_df[['movieId'] + self.one_hot_genre_columns], on='movieId', how='left'
            )
            ug_counts = ugr.groupby('userId')[self.one_hot_genre_columns].sum()
    
            def genre_entropy(row):
                pos = row[row > 0]
                if pos.empty:
                    return 0.0
                p = pos / pos.sum()
                return float(entropy(p, base=2))
    
            user_genre_div = ug_counts.apply(genre_entropy, axis=1).rename('user_genre_diversity')
    
            # per-user genre distribution (for genre_align)
            u_pref = ug_counts.div(ug_counts.sum(axis=1).replace(0, 1), axis=0).fillna(0.0)
            self.user_genre_pref = u_pref
    
            user_features_df = (self.user_factors_df
                                .merge(user_stats, on='userId', how='left')
                                .merge(user_newness_pref, on='userId', how='left')
                                .merge(user_genre_div, on='userId', how='left')) \
                .fillna({'user_avg_rating': trainset_svd.global_mean,
                         'user_num_ratings': 0,
                         'user_newness_pref': self.median_year,
                         'user_genre_diversity': 0.0})
            self.user_features_df = user_features_df
    
            # Movie features frame 
            logger.info("Finalizing movie features (train-only stats).")
            movie_meta_cols = (['movieId', 'num_genres', 'year', 'is_old_movie', 'is_recent_movie',
                                'movie_genre_avg_popularity'] + one_hot_decade_columns + self.one_hot_genre_columns)
            base_movie_meta = movies_df[movie_meta_cols].set_index('movieId')
    
            movie_stats_train = ratings_train.groupby('movieId')['rating'].agg(['mean', 'count']).rename(
                columns={'mean': 'movie_avg_rating', 'count': 'movie_num_ratings'}
            )
            self.movie_features_df = (item_factors_df.merge(movie_stats_train, on='movieId', how='left')
                                      .merge(base_movie_meta, on='movieId', how='left'))
    
            # Fill NaNs & keep numeric types stable
            self.movie_features_df['movie_avg_rating'] = self.movie_features_df['movie_avg_rating'].fillna(trainset_svd.global_mean)
            self.movie_features_df['movie_num_ratings'] = self.movie_features_df['movie_num_ratings'].fillna(0).astype(int)
            self.movie_features_df['year'] = self.movie_features_df['year'].fillna(self.median_year).astype(float)
            self.movie_features_df['num_genres'] = self.movie_features_df['num_genres'].fillna(0).astype(int)
            self.movie_features_df['is_old_movie'] = self.movie_features_df['is_old_movie'].fillna(0).astype(int)
            self.movie_features_df['is_recent_movie'] = self.movie_features_df['is_recent_movie'].fillna(0).astype(int)
            self.movie_features_df['movie_genre_avg_popularity'] = self.movie_features_df['movie_genre_avg_popularity'].fillna(self.global_avg_movie_rating)
            for col in one_hot_decade_columns + self.one_hot_genre_columns:
                self.movie_features_df[col] = self.movie_features_df[col].fillna(0)
            if 'movieId' in self.movie_features_df.columns:
                self.movie_features_df = self.movie_features_df.set_index('movieId')
    
            # Optional log-counts
            self.movie_features_df['log_movie_num_ratings'] = np.log1p(self.movie_features_df['movie_num_ratings'])
            self.user_features_df['log_user_num_ratings'] = np.log1p(self.user_features_df['user_num_ratings'])
    
            # Ranking dataset (positive vs negatives)
            logger.info("Building implicit ranking dataset.")
            rating_threshold = 4.0
            neg_per_pos = 15
    
            # Positives: ratings >= threshold
            pos_mask = ratings_train['rating'] >= rating_threshold
            pos_df = ratings_train.loc[pos_mask, ['userId','movieId']].copy()
            pos_df['label'] = 1.0
    
            # Negatives: sample unseen per user
            all_items = set(self.movie_features_df.index.tolist())
            user2items = ratings_train.groupby('userId')['movieId'].apply(set).to_dict()
    
            neg_rows = []
            rng = np.random.default_rng(42)
            for u, seen in user2items.items():
                p = int((pos_df['userId'] == u).sum())
                if p == 0:
                    continue
                pool = list(all_items - seen)
                if not pool:
                    continue
    
                pop_series = self.movie_features_df.loc[pool, 'movie_num_ratings'] \
                             if 'movie_num_ratings' in self.movie_features_df.columns else pd.Series(1, index=pool)
                thr = float(pop_series.quantile(0.8))  # top 20% = popular
                head = [m for m in pool if float(pop_series.get(m, 0)) >= thr]
                tail = [m for m in pool if float(pop_series.get(m, 0)) <  thr]
    
                take = min(p * neg_per_pos, len(pool))
                h_take = min(int(take * 0.5), len(head))  # 50% popular negatives
                t_take = take - h_take
    
                neg_sample = []
                if h_take > 0:
                    neg_sample.extend(rng.choice(head, size=h_take, replace=False).tolist())
                if t_take > 0:
                    neg_sample.extend(rng.choice(tail if tail else pool, size=t_take, replace=False).tolist())
    
                for m in neg_sample:
                    neg_rows.append([u, int(m), 0.0])
    
            neg_df = pd.DataFrame(neg_rows, columns=['userId','movieId','label'])
    
            # Combine implicit dataset
            imp_df = pd.concat([pos_df[['userId','movieId','label']],
                                neg_df[['userId','movieId','label']]], axis=0, ignore_index=True)
    
            # Merge features 
            rank_merge = imp_df.merge(self.user_features_df, on='userId', how='left') \
                               .merge(self.movie_features_df, on='movieId', how='left')
    
            gcols = self.one_hot_genre_columns
            def _add_genre_alignment_rows(df):
                up = self.user_genre_pref.reindex(df['userId']).fillna(0.0)
                mg = df[gcols].fillna(0.0)
                return (up.to_numpy() * mg.to_numpy()).sum(axis=1)
            if 'genre_align' not in rank_merge.columns:
                rank_merge['genre_align'] = _add_genre_alignment_rows(rank_merge)
    
            # mf_dot from SVD factors
            uf_cols = [c for c in rank_merge.columns if c.startswith('uf_svd_')]
            if_cols = [c for c in rank_merge.columns if c.startswith('if_svd_')]
            rank_merge['mf_dot'] = (rank_merge[uf_cols].values * rank_merge[if_cols].values).sum(axis=1)
    
            # Build X/y for ranker
            drop_cols_rank = ['userId','movieId','timestamp','title','genres','decade','rating']
            feature_drop = [c for c in drop_cols_rank if c in rank_merge.columns]
            if 'label' in rank_merge.columns:
                feature_drop.append('label')
            X_full_rank = rank_merge.drop(columns=feature_drop, errors='ignore')
            y_full_rank = rank_merge['label'].astype(float)
    
            # Fill NaNs
            fill_map = {
                'user_avg_rating': self.global_avg_movie_rating,
                'user_num_ratings': 0,
                'user_newness_pref': self.median_year,
                'user_genre_diversity': 0.0,
                'log_user_num_ratings': 0.0,
                'movie_avg_rating': self.global_avg_movie_rating,
                'movie_num_ratings': 0,
                'log_movie_num_ratings': 0.0,
            }
            X_full_rank = X_full_rank.fillna(value=fill_map).fillna(0)
    
            # Grouped train/val split by user
            gss_rank = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            tr_idx_r, va_idx_r = next(gss_rank.split(X_full_rank, groups=rank_merge['userId']))
    
            X_tr = X_full_rank.iloc[tr_idx_r]; y_tr = y_full_rank.iloc[tr_idx_r]
            X_va = X_full_rank.iloc[va_idx_r]; y_va = y_full_rank.iloc[va_idx_r]
            u_tr = rank_merge['userId'].iloc[tr_idx_r].to_numpy()
            u_va = rank_merge['userId'].iloc[va_idx_r].to_numpy()
    
            # Sort so groups are contiguous 
            order_tr = np.argsort(u_tr, kind='mergesort')
            order_va = np.argsort(u_va, kind='mergesort')
            X_tr = X_tr.iloc[order_tr]; y_tr = y_tr.iloc[order_tr]; u_tr = u_tr[order_tr]
            X_va = X_va.iloc[order_va]; y_va = y_va.iloc[order_va]; u_va = u_va[order_va]
            _, group_tr = np.unique(u_tr, return_counts=True)
            _, group_va = np.unique(u_va, return_counts=True)
    
            # Align model columns and explainer references
            self.original_X_columns = [str(c) for c in X_tr.columns]
            X_tr = X_tr[self.original_X_columns]
            X_va = X_va[self.original_X_columns]
            self.X_train_ref = X_tr.copy()
            self.shap_background = self.X_train_ref.sample(n=min(1000, len(self.X_train_ref)), random_state=42)
    
            # Monotone constraints: enforce non-decreasing for genre_align only
            constraints = [('1' if col == 'genre_align' else '0') for col in self.original_X_columns]
    
            # Train XGBRanker 
            logger.info("Training XGBRanker (pairwise).")
            self.model = XGBRanker(
                objective='rank:pairwise',
                n_estimators=2000,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1,
                eval_metric='ndcg',
                early_stopping_rounds=50,
                monotone_constraints=f"({','.join(constraints)})"
            )
            self.model.fit(
                X_tr, y_tr,
                group=group_tr.tolist(),
                eval_set=[(X_va, y_va)],
                eval_group=[group_va.tolist()],
                verbose=False
            )
    
            # Optional: check monotonicity holds for a few probes
            try:
                self._assert_monotone_genre_align()
                logger.info("Monotonicity check passed for genre_align.")
            except Exception as e:
                logger.warning(f"Monotonicity check failed: {e}")
    
            # LIME explainer 
            self.lime_explainer = llt.LimeTabularExplainer(
                training_data=self.X_train_ref.values,
                feature_names=self.X_train_ref.columns.tolist(),
                mode='regression',          
                discretize_continuous=True,
                sample_around_instance=True,
                random_state=42
            )
    
            # SHAP explainer 
            try:
                bg = self.X_train_ref.sample(n=min(200, len(self.X_train_ref)), random_state=42).to_numpy()
                self.shap_explainer = shap.TreeExplainer(
                    self.model,
                    data=bg,
                    feature_perturbation="interventional",
                    model_output="raw"
                )
            except Exception:
                masker = shap.maskers.Independent(self.X_train_ref.to_numpy())
                self.shap_explainer = shap.Explainer(self.model, masker)
    
            # Spearman test
            try:
                test_merge_rank = ratings_test[['userId','movieId','rating']] \
                    .merge(self.user_features_df, on='userId', how='left') \
                    .merge(self.movie_features_df, on='movieId', how='left')
    
                if 'genre_align' in self.original_X_columns:
                    test_merge_rank['genre_align'] = _add_genre_alignment_rows(test_merge_rank)
    
                uf_cols_t = [c for c in test_merge_rank.columns if c.startswith('uf_svd_')]
                if_cols_t = [c for c in test_merge_rank.columns if c.startswith('if_svd_')]
                if 'mf_dot' in self.original_X_columns and uf_cols_t and if_cols_t:
                    test_merge_rank['mf_dot'] = (
                        test_merge_rank[uf_cols_t].values * test_merge_rank[if_cols_t].values
                    ).sum(axis=1)
    
                drop_cols_rank2 = ['userId','movieId','timestamp','title','genres','decade','label']
                X_test_rank = test_merge_rank.drop(columns=[c for c in drop_cols_rank2 if c in test_merge_rank.columns], errors='ignore')
                X_test_rank = X_test_rank.fillna(value=fill_map).fillna(0)
                X_test_rank = X_test_rank.reindex(columns=self.original_X_columns, fill_value=0)
    
                from scipy.stats import spearmanr
                y_test = test_merge_rank['rating'].astype(float)
                scores_test = self.model.predict(X_test_rank)
                rho, _ = spearmanr(y_test, scores_test)
                logger.info(f"Spearman (ratings vs rank scores, held-out users): {rho:.3f}")
            except Exception as e:
                logger.warning(f"Ranking metric eval failed: {e}")
    
            #  Mappings 
            self.ratings_df = ratings_train   
            self.ratings_test_df = ratings_test
            self.movies_df = movies_df
            self.movie_id_to_title = movies_df.set_index('movieId')['title'].astype(str).to_dict()
            self.title_to_movie_id = {title: mid for mid, title in self.movie_id_to_title.items()}
            try:
                self.user_factors_df.index = self.user_factors_df.index.astype(ratings_train['userId'].dtype)
            except Exception:
                pass
    
            # Ranking evaluation logs
            try:
                for k in (5, 10):
                    m_loo = self.evaluate_ranking(k=k, protocol='loo',  rating_threshold=4.0, num_negatives=100, users_limit=500)
                    m_test = self.evaluate_ranking(k=k, protocol='test_users', rating_threshold=4.0, num_negatives=100, users_limit=500)
                    logger.info(
                        f"[Ranking] LOO@{k}: recall={m_loo[f'recall@{k}']:.3f}, ndcg={m_loo[f'ndcg@{k}']:.3f}, hit={m_loo[f'hitrate@{k}']:.3f} "
                        f"| TEST@{k}: recall={m_test[f'recall@{k}']:.3f}, ndcg={m_test[f'ndcg@{k}']:.3f}, hit={m_test[f'hitrate@{k}']:.3f} "
                        f"(users: LOO={m_loo['users_evaluated']}, TEST={m_test['users_evaluated']}; "
                        f"avg_pos/user: LOO={m_loo['avg_positives_per_user']:.2f}, TEST={m_test['avg_positives_per_user']:.2f})"
                    )
            except Exception as e:
                logger.warning(f"Ranking metrics failed: {e}")
    
            self.is_trained = True
            logger.info("Model training completed successfully.")
    
        except Exception as e:
            logger.error(f"Error during model training: {str(e)}")
            raise e


    def _predict_user_item_scores(self, user_id, candidate_movie_ids):
    
        # Filter to candidates with existing features
        cand_ids = [mid for mid in candidate_movie_ids if mid in self.movie_features_df.index]
        if not cand_ids:
            return pd.Series(dtype=float)
    
        movie_block = self.movie_features_df.loc[cand_ids].copy()
    
        # user row or cold-start defaults 
        if hasattr(self, "user_features_df") and user_id in self.user_features_df.index:
            urow = self.user_features_df.loc[user_id]
        else:
            defaults = {
                'user_avg_rating': getattr(self, "global_avg_movie_rating", 3.5),
                'user_num_ratings': 0.0,
                'user_newness_pref': getattr(self, "median_year", 2000.0),
                'user_genre_diversity': 0.0,
                'log_user_num_ratings': 0.0,
            }
            urow = pd.Series(defaults, dtype=float)
            # mean user factors as fallback
            if getattr(self, "user_factors_df", None) is not None and not self.user_factors_df.empty:
                for col, val in self.user_factors_df.mean(numeric_only=True).items():
                    urow[col] = float(val)
    
        # Add user scalar features as columns (only if those columns exist in the model design)
        for col, val in urow.items():
            if col not in movie_block.columns and col in getattr(self, "original_X_columns", []):
                movie_block[col] = float(val)
    
        # Genre alignment 
        if 'genre_align' in self.original_X_columns:
            gcols = [c for c in self.one_hot_genre_columns if c in movie_block.columns]
            if gcols:
                if hasattr(self, "user_genre_pref") and user_id in self.user_genre_pref.index:
                    up = self.user_genre_pref.loc[user_id].reindex(gcols).fillna(0.0).to_numpy(dtype=float)
                else:
                    up = np.zeros(len(gcols), dtype=float)
                mg = movie_block[gcols].to_numpy(dtype=float, copy=False)
                movie_block['genre_align'] = (mg * up).sum(axis=1)
            else:
                movie_block['genre_align'] = 0.0
    
        # mf_dot from SVD 
        uf_cols = [c for c in self.original_X_columns if c.startswith('uf_svd_')]
        if_cols = [c for c in self.original_X_columns if c.startswith('if_svd_')]
        if 'mf_dot' in self.original_X_columns and uf_cols and if_cols:
            u_vec = np.array([float(urow.get(c, 0.0)) for c in uf_cols], dtype=float)  # [F]
            m_mat = movie_block[if_cols].to_numpy(dtype=float, copy=False)              # [N,F]
            movie_block['mf_dot'] = (m_mat * u_vec).sum(axis=1)
    
        # Align to the training design matrix and predict
        X = movie_block.reindex(columns=self.original_X_columns, fill_value=0.0)
        preds = self.model.predict(X)
        return pd.Series(preds, index=cand_ids, dtype=float)
    
    
    def evaluate_ranking(self, k=10, protocol='loo', rating_threshold=4.0,
                     num_negatives=100, users_limit=None, random_state=42,
                     positives_strategy='last'):
        rng = np.random.default_rng(random_state)
    
        if protocol == 'loo':
            if not hasattr(self, "ratings_df"):
                raise RuntimeError("ratings_df not found.")
            ratings = self.ratings_df.copy()
            if 'timestamp' in ratings.columns:
                ratings = ratings.sort_values(['userId', 'timestamp'])
            groups = ratings.groupby('userId')
            users = list(groups.groups.keys())
            if users_limit is not None:
                users = users[:users_limit]
    
            positives_by_user, train_items_by_user = {}, {}
            for u in users:
                g = groups.get_group(u)
                train_items_by_user[u] = set(g['movieId'].tolist())
                pos_g = g[g['rating'] >= rating_threshold]
                if pos_g.empty:
                    continue
                holdout_mid = int(pos_g.iloc[-1]['movieId'])  # last positive
                positives_by_user[u] = [holdout_mid]
    
        elif protocol == 'test_users':
            if not hasattr(self, "ratings_test_df"):
                raise RuntimeError("ratings_test_df not found.")
            ratings = self.ratings_test_df.copy()
            if 'timestamp' in ratings.columns:
                ratings = ratings.sort_values(['userId', 'timestamp'])
            groups = ratings.groupby('userId')
            users = list(groups.groups.keys())
            if users_limit is not None:
                users = users[:users_limit]
        
            train_hist = {}
            if hasattr(self, "ratings_df"):
                train_hist = self.ratings_df.groupby('userId')['movieId'].apply(set).to_dict()
        
            positives_by_user, train_items_by_user = {}, {}
            for u in users:
                g = groups.get_group(u)
                all_hist = set(g['movieId'].tolist()) | train_hist.get(u, set())
                train_items_by_user[u] = all_hist
                pos_g = g[g['rating'] >= rating_threshold]
                if pos_g.empty:
                    continue
                if positives_strategy == 'last':
                    # single hold-out positive 
                    positives_by_user[u] = [int(pos_g.iloc[-1]['movieId'])]
                else:  
                    positives_by_user[u] = [int(m) for m in pos_g['movieId'].tolist()]
        else:
            raise ValueError("protocol must be 'loo' or 'test_users'.")
    
        if not positives_by_user:
            return {'users_evaluated': 0, f'recall@{k}': 0.0, f'ndcg@{k}': 0.0, f'hitrate@{k}': 0.0, 'avg_positives_per_user': 0.0}
    
        all_movie_ids = set(self.movie_features_df.index.tolist())
        recalls, ndcgs, hitrates, pos_counts = [], [], [], []
        users_eval = 0
    
        for u, pos_list in positives_by_user.items():
            exclude = train_items_by_user.get(u, set())
            candidates = set(pos_list)
    
            # sample negatives
            neg_pool = list(all_movie_ids - exclude - candidates)
            if not neg_pool:
                continue
            n_take = min(num_negatives, len(neg_pool))
            negatives = set(rng.choice(neg_pool, size=n_take, replace=False).tolist())
            candidates |= negatives
            candidates = list(candidates)
    
            # score and rank
            scores = self._predict_user_item_scores(u, candidates)
            if scores.empty:
                continue
            ranked = scores.sort_values(ascending=False)
            topk = ranked.index.tolist()[:k]
    
            # recall@k
            hits = sum(1 for m in pos_list if m in topk)
            recall_k = hits / float(len(pos_list))
    
            # ndcg@k 
            rank_list = ranked.index.tolist()
            idx_map = {mid: i + 1 for i, mid in enumerate(rank_list)}  # 1-based
            
            # DCG@K with binary relevance
            dcg = 0.0
            for m in pos_list:
                r = idx_map.get(m)
                if r is not None and r <= k:
                    dcg += 1.0 / np.log2(r + 1.0)

            hits_possible = min(len(pos_list), k)
            idcg = sum(1.0 / np.log2(r + 1.0) for r in range(1, hits_possible + 1))
            
            ndcg_k = (dcg / idcg) if idcg > 0 else 0.0
    
            # hitrate@k
            hitrate_k = 1.0 if hits > 0 else 0.0
    
            recalls.append(recall_k)
            ndcgs.append(ndcg_k)
            hitrates.append(hitrate_k)
            pos_counts.append(len(pos_list))
            users_eval += 1
    
        return {
            'users_evaluated': users_eval,
            f'recall@{k}': float(np.mean(recalls) if recalls else 0.0),
            f'ndcg@{k}': float(np.mean(ndcgs) if ndcgs else 0.0),
            f'hitrate@{k}': float(np.mean(hitrates) if hitrates else 0.0),
            'avg_positives_per_user': float(np.mean(pos_counts) if pos_counts else 0.0),
        }
    
    def get_recommendations(self, user_ratings_input, n=10):
        """
        Rank top-N unseen movies for an ad-hoc user using XGBRanker scores blended with
        genre alignment and latent interaction, with a penalty for overly popular movies.
        Returns items sorted by a normalized 'final' score.
        """
    
        # Parse input and build user profile 
        liked_movie_ids, input_ratings = set(), []
        for title, rating in (user_ratings_input or []):
            mid = self.title_to_movie_id.get(title) if hasattr(self, "title_to_movie_id") else None
            if mid is not None:
                liked_movie_ids.add(mid)
                try:
                    input_ratings.append(float(rating))
                except Exception:
                    pass
    
        user_avg = float(np.mean(input_ratings)) if input_ratings else getattr(self, "global_avg_movie_rating", 3.5)
        user_count = len(input_ratings)
        user_newness_pref = getattr(self, "median_year", 2000.0)
    
        # Genre preference from liked movies 
        gcols = getattr(self, "one_hot_genre_columns", [])
        if gcols and hasattr(self, "movies_df") and len(liked_movie_ids) > 0:
            liked = (self.movies_df.set_index('movieId')[gcols]
                     .reindex(list(liked_movie_ids))
                     .fillna(0.0))
            u_pref = liked.sum(axis=0)
            denom = float(u_pref.sum()) if float(u_pref.sum()) > 0 else 1.0
            u_pref = (u_pref / denom).reindex(gcols).fillna(0.0)
        else:
            u_pref = pd.Series({c: 0.0 for c in gcols}, dtype=float)
    
        # Estimate SVD user factors from similar users
        est_factors = None
        try:
            if len(liked_movie_ids) > 0 and hasattr(self, "find_similar_users") and hasattr(self, "ratings_df"):
                sim_users = self.find_similar_users(liked_movie_ids, self.ratings_df, 4.0)
                if getattr(self, "user_factors_df", None) is not None and not self.user_factors_df.empty:
                    valid_sim = self.user_factors_df.index.intersection(sim_users)
                    if len(valid_sim) > 0:
                        est_factors = self.user_factors_df.loc[valid_sim].mean(numeric_only=True)
        except Exception:
            pass
        if est_factors is None and getattr(self, "user_factors_df", None) is not None and not self.user_factors_df.empty:
            est_factors = self.user_factors_df.mean(numeric_only=True)
        if not isinstance(est_factors, pd.Series):
            est_factors = pd.Series(dtype=float)
    
        # Get candidate pool 
        all_items = set(self.movie_features_df.index.tolist())
        candidates = (list(all_items - liked_movie_ids) if len(liked_movie_ids) else list(all_items))
        if not candidates:
            return []
    
        movie_block = self.movie_features_df.loc[candidates].copy()
    
        # Batch-add user scalar features 
        user_feats = {
            'user_avg_rating': float(user_avg),
            'user_num_ratings': float(user_count),
            'user_newness_pref': float(user_newness_pref),
            'user_genre_diversity': 0.0,
            'log_user_num_ratings': float(np.log1p(user_count)),
        }
        for k, v in est_factors.items():  # uf_svd_* if present
            user_feats[str(k)] = float(v)
    
        needed = [c for c in getattr(self, "original_X_columns", [])
                  if (c in user_feats) and (c not in movie_block.columns)]
        if needed:
            vals = np.array([user_feats[c] for c in needed], dtype=np.float64)
            tile = np.tile(vals.reshape(1, -1), (len(movie_block), 1))
            movie_block.loc[:, needed] = tile
    
        # Compute genre_align and mf_dot 
        if 'genre_align' in getattr(self, "original_X_columns", []):
            gcols_present = [c for c in gcols if c in movie_block.columns]
            if gcols_present:
                up_vec = u_pref.reindex(gcols_present).fillna(0.0).to_numpy(dtype=float)
                mg = movie_block[gcols_present].to_numpy(dtype=float, copy=False)
                movie_block['genre_align'] = (mg * up_vec).sum(axis=1)
            else:
                movie_block['genre_align'] = 0.0
    
        uf_cols = [c for c in getattr(self, "original_X_columns", []) if c.startswith('uf_svd_')]
        if_cols = [c for c in getattr(self, "original_X_columns", []) if c.startswith('if_svd_')]
        if 'mf_dot' in getattr(self, "original_X_columns", []) and uf_cols and if_cols:
            u_vec = np.array([float(user_feats.get(c, 0.0)) for c in uf_cols], dtype=float)  # [F]
            if set(if_cols).issubset(movie_block.columns):
                m_mat = movie_block[if_cols].to_numpy(dtype=float, copy=False)
                movie_block['mf_dot'] = (m_mat * u_vec).sum(axis=1)
            else:
                movie_block['mf_dot'] = 0.0
    
        # Predict ranker scores 
        X = movie_block.reindex(columns=self.original_X_columns, fill_value=0.0).astype('float64', copy=False)
        base_scores = np.asarray(self.model.predict(X), dtype=float)
        base_scores = np.nan_to_num(base_scores, nan=0.0, posinf=0.0, neginf=0.0)
    
        # Blend with auxiliary signals and de-bias popularity 
        sig = pd.DataFrame(index=movie_block.index)
        sig['base'] = base_scores
        sig['genre_align'] = movie_block['genre_align'] if 'genre_align' in movie_block.columns else 0.0
        sig['mf_dot'] = movie_block['mf_dot'] if 'mf_dot' in movie_block.columns else 0.0
        pop_cols = [c for c in ['pop_rank','avg_rank','log_movie_num_ratings','movie_num_ratings'] if c in movie_block.columns]
        sig['pop'] = movie_block[pop_cols[0]] if pop_cols else 0.0
    
        def _z(s):
            s = pd.Series(s, index=sig.index, dtype='float64')
            std = float(s.std())
            return (s - float(s.mean())) / (std if std > 1e-8 else 1.0)
    
        # Anti-popularity weights
        ALPHA, BETA, GAMMA = 0.5, 0.3, 0.4
        sig['final'] = _z(sig['base']) + ALPHA*_z(sig['genre_align']) + BETA*_z(sig['mf_dot']) - GAMMA*_z(sig['pop'])
    
        # Select top-N recommendations
        order = np.argsort(-sig['final'].to_numpy())
        top_idx = order[:int(n)]
        top_movie_ids = sig.index.to_numpy()[top_idx]
        top_final = sig['final'].to_numpy()[top_idx]
        
        gcols = self.one_hot_genre_columns
        
        # Build user_genre_vec EXACTLY like _select_decoy_movie
        top_ids = list(top_movie_ids)  # already computed
        user_genre_vec = np.zeros((1, len(gcols)), dtype=float)
        if top_ids:
            valid_liked_ids = self.movie_features_df.index.intersection(top_ids)
            if not valid_liked_ids.empty:
                user_genre_vec = (
                    self.movie_features_df
                    .loc[valid_liked_ids, gcols]
                    .mean()
                    .values.reshape(1, -1)
                )
        
        # Compute cosine per top movie using the same one-liner you use in the decoy code
        cos_by_mid = {}
        for mid in top_ids:
            mg = self.movie_features_df.loc[int(mid), gcols].values.reshape(1, -1)
            sim = float(cosine_similarity(user_genre_vec, mg)[0, 0])
            cos_by_mid[int(mid)] = sim
    
        # Return payload 
        out = []
        for mid, sc in zip(top_movie_ids, top_final):
            out.append({
                'movieId': int(mid),
                'title': self.movie_id_to_title.get(mid, str(mid)),
                'predicted_score': float(sc),   # blended ranking score
                'predicted_rating': self._score_to_predicted_rating(sc),  # raw model score normalized to 1-5
                'genre_similarity': float(cos_by_mid[int(mid)]),   
                'explanation_type': 'none',
                'explanation': None,
                'is_decoy': False,
            })
        return out
    
    def _make_user_item_background(self, user_id=None, n=200, random_state=42):
        
        rng = np.random.default_rng(random_state)
    
        # Sample items
        m_idx = self.movie_features_df.index.to_numpy()
        take = int(min(n, len(m_idx))) if len(m_idx) else 0
        if take == 0:
            raise RuntimeError("movie_features_df is empty; cannot build SHAP background.")
        sample_ids = rng.choice(m_idx, size=take, replace=False).tolist()
        block = self.movie_features_df.loc[sample_ids].copy()
    
        # User row (seen) or cold-start defaults
        if user_id is not None and hasattr(self, "user_features_df") and user_id in self.user_features_df.index:
            u = self.user_features_df.loc[user_id]
        else:
            # Cold start defaults + mean SVD factors
            u = pd.Series({
                'user_avg_rating': getattr(self, "global_avg_movie_rating", 3.5),
                'user_num_ratings': 0.0,
                'user_newness_pref': getattr(self, "median_year", 2000.0),
                'user_genre_diversity': 0.0,
                'log_user_num_ratings': 0.0,
            }, dtype=float)
            if getattr(self, "user_factors_df", None) is not None and not self.user_factors_df.empty:
                for c in self.user_factors_df.columns:
                    if str(c).startswith('uf_svd_'):
                        u[str(c)] = float(self.user_factors_df[c].mean())
    
        # Add any missing user columns 
        for c in self.original_X_columns:
            if c not in block.columns and c in u.index:
                block[c] = float(u[c])
    
        # Recompute mf_dot 
        uf_cols = [c for c in self.original_X_columns if c.startswith('uf_svd_')]
        if_cols = [c for c in self.original_X_columns if c.startswith('if_svd_')]
        if 'mf_dot' in self.original_X_columns and uf_cols and if_cols and set(if_cols).issubset(block.columns):
            u_vec = np.array([float(u.get(c, 0.0)) for c in uf_cols], dtype=float)
            m_mat = block[if_cols].to_numpy(dtype=float, copy=False)
            block['mf_dot'] = (m_mat * u_vec).sum(axis=1)
    
        # Align columns and dtype
        block = block.reindex(columns=self.original_X_columns, fill_value=0.0).astype('float64', copy=False)
        return block
    


    def _assert_monotone_genre_align(self, n_steps=7):
        if 'genre_align' not in self.original_X_columns:
            return
        base = self.X_train_ref.iloc[0].reindex(self.original_X_columns).astype('float64').copy()
        vals = np.linspace(0.0, 1.0, n_steps)
        rows = []
        for v in vals:
            r = base.copy()
            r['genre_align'] = float(v)
            rows.append(r.values)
        X = pd.DataFrame(rows, columns=self.original_X_columns).astype('float64')
        preds = self.model.predict(X)
        if np.any(np.diff(preds) < -1e-8):
            raise AssertionError("Monotonicity violated for genre_align")

    def find_similar_users(self, liked_movie_ids, ratings_df, thresh=4.0):
        users = set()
        for m_id in liked_movie_ids:
            dfm = ratings_df[(ratings_df.movieId == m_id) & (ratings_df.rating >= thresh)]
            users.update(dfm.userId.tolist())
        return list(users)
    
    def get_recommendations_for_study(self, user_ratings_input, n=5):
        recommendations = self.get_recommendations(user_ratings_input, n + 5)
        if not recommendations:
            return []
    
        top_recommendations = recommendations[:n]
    
        # Insert decoy
        decoy_movie = self._select_decoy_movie(recommendations, top_recommendations)
        if decoy_movie:
            replace_idx = random.randint(0, len(top_recommendations) - 1)
            top_recommendations[replace_idx] = decoy_movie
    
        # Assign explanation types
        explanation_types = ['none', 'basic', 'shap', 'lime', 'llm']
        random.shuffle(explanation_types)  # Randomize order for each batch
    
        for rec, explanation_type in zip(top_recommendations, explanation_types):
            rec['is_decoy'] = rec.get('is_decoy', False)
            rec['explanation_type'] = explanation_type
            rec['explanation'] = self.generate_explanation(rec, user_ratings_input, explanation_type)
    
        return top_recommendations
            
    def _select_decoy_movie(self, all_recommendations, top_recommendations):
        try:
            top_ids = {rec['movieId'] for rec in top_recommendations}
    
            # Build user genre profile 
            liked_movie_ids = [rec['movieId'] for rec in top_recommendations]
            user_genre_vec = np.zeros((1, len(self.one_hot_genre_columns)))
    
            if liked_movie_ids:
                valid_liked_ids = self.movie_features_df.index.intersection(liked_movie_ids)
                if not valid_liked_ids.empty:
                    user_genre_vec = self.movie_features_df.loc[
                        valid_liked_ids, self.one_hot_genre_columns
                    ].mean().values.reshape(1, -1)
    
            # Select "middle-of-the-road" candidates 
            candidates = []
            for mid, mf in self.movie_features_df.iterrows():
                if mid in top_ids:
                    continue
    
                # Compute similarity to user's preferences
                sim = float(
                    cosine_similarity(
                        user_genre_vec, mf[self.one_hot_genre_columns].values.reshape(1, -1)
                    )[0, 0]
                )
    
                # Use movie_avg_rating and movie_num_ratings
                global_avg = mf.get("movie_avg_rating", 3.5)
                num_ratings = mf.get("movie_num_ratings", 100)
    
                # Criteria for plausible average recommendations
                if (
                    0.15 <= sim <= 0.4
                    and 3.0 <= global_avg <= 3.7
                    and 50 <= num_ratings 
                ):
                    candidates.append({
                        "movieId": int(mid),
                        "title": self.movie_id_to_title.get(mid, "Unknown"),
                        "predicted_rating": float(global_avg),  
                        "genre_similarity": sim,
                    })
    
            # Sort by genericness 
            if candidates:
                candidates.sort(key=lambda x: abs(x["predicted_rating"] - 2.0))
                decoy = random.choice(candidates[:10]) if len(candidates) > 10 else candidates[0]
            else:
                # If nothing is there, pick any non-top recommendation
                fallback_candidates = [rec for rec in all_recommendations if rec['movieId'] not in top_ids]
                if not fallback_candidates:
                    return None
                decoy = random.choice(fallback_candidates)
    
            # Make it appear as a strong recommendation 
            decoy_display = decoy.copy()
            decoy_display["predicted_score"] = decoy_display.get("predicted_score", decoy_display["predicted_rating"])
            decoy_display["is_decoy"] = True
    
            logger.info(
                f"Selected decoy: {decoy_display['title']} "
                f"(real avg_rating={decoy.get('predicted_rating', 3.5):.2f}, "
                f"genre_sim={decoy['genre_similarity']:.3f})"
            )
    
            return decoy_display
    
        except Exception as e:
            logger.warning(f"Could not select decoy movie: {str(e)}")
            return None
        
    def _score_to_predicted_rating(self, s: float) -> float:
        s = float(s)
        return float(2.5 + 2.0 * np.tanh(s / 2.0))
    
    def generate_explanation(self, recommendation, user_ratings_input, explanation_type):
        if explanation_type == 'none':
            return None
        elif explanation_type == 'basic':
            return {'type': 'basic', 'content': None}
        elif explanation_type == 'shap':
            return self.generate_shap_explanation(recommendation, user_ratings_input)
        elif explanation_type == 'lime':
            return self.generate_lime_explanation(recommendation, user_ratings_input)
        elif explanation_type == 'llm':
            return self.generate_llm_explanation(recommendation, user_ratings_input)
        
        return None

    def generate_shap_explanation(self, recommendation, user_ratings_input, user_id=None):
        try:
            movieId = recommendation['movieId']
    
            # Build feature vector for this (user, movie)
            liked_movie_ids, valid_ratings = set(), []
            for title, rating in (user_ratings_input or []):
                mid = self.title_to_movie_id.get(title) if hasattr(self, "title_to_movie_id") else None
                if mid is not None:
                    liked_movie_ids.add(mid)
                    try:
                        valid_ratings.append(float(rating))
                    except Exception:
                        pass
    
            user_avg = float(np.mean(valid_ratings)) if valid_ratings else getattr(self, "global_avg_movie_rating", 3.5)
            user_count = len(valid_ratings)
            user_newness_pref = getattr(self, "median_year", 2000.0)
    
            # SVD user factors via similar users 
            est_factors = None
            try:
                if liked_movie_ids and hasattr(self, "find_similar_users") and hasattr(self, "ratings_df"):
                    sim_users = self.find_similar_users(liked_movie_ids, self.ratings_df, 4.0)
                    if getattr(self, "user_factors_df", None) is not None and not self.user_factors_df.empty:
                        valid_sim = self.user_factors_df.index.intersection(sim_users)
                        if len(valid_sim) > 0:
                            est_factors = self.user_factors_df.loc[valid_sim].mean(numeric_only=True)
            except Exception:
                pass
            if est_factors is None and getattr(self, "user_factors_df", None) is not None and not self.user_factors_df.empty:
                est_factors = self.user_factors_df.mean(numeric_only=True)
            if not isinstance(est_factors, pd.Series):
                est_factors = pd.Series(dtype=float)
    
            # Construct fv (single-row DataFrame aligned to training columns)
            if movieId not in self.movie_features_df.index:
                return None
            mf = self.movie_features_df.loc[movieId]
    
            user_feats = {
                'user_avg_rating': user_avg,
                'user_num_ratings': float(user_count),
                'user_newness_pref': user_newness_pref,
                'user_genre_diversity': 0.0,
                'log_user_num_ratings': float(np.log1p(user_count))
            }
            for k, v in est_factors.items():
                user_feats[str(k)] = float(v)
    
            row = {}
            for col in self.original_X_columns:
                if col in mf.index:
                    row[col] = float(mf[col])
                elif col in user_feats:
                    row[col] = float(user_feats[col])
                else:
                    row[col] = 0.0
            fv = pd.DataFrame([row], columns=self.original_X_columns).astype('float64', copy=False)
    
            # Recompute mf_dot if required
            uf_cols = [c for c in self.original_X_columns if c.startswith('uf_svd_')]
            if_cols = [c for c in self.original_X_columns if c.startswith('if_svd_')]
            if 'mf_dot' in self.original_X_columns and uf_cols and if_cols and set(if_cols).issubset(fv.columns):
                u_vec = np.array([float(user_feats.get(c, 0.0)) for c in uf_cols], dtype=float)
                m_mat = fv[if_cols].to_numpy(dtype=float, copy=False)
                fv['mf_dot'] = (m_mat * u_vec).sum(axis=1)
    
            # Build per-user background & explainer 
            bg_df = self._make_user_item_background(user_id=user_id, n=200, random_state=42)
            bg = bg_df.to_numpy()
    
            if self.shap_explainer is None or getattr(self, "_shap_bg_shape", None) != bg.shape:
                # Recreate explainer when background changes shape
                self.shap_explainer = shap.TreeExplainer(
                    self.model,
                    data=bg,
                    feature_perturbation="interventional",
                    model_output="raw"
                )
                self._shap_bg_shape = bg.shape
    
            # Compute SHAP values
            try:
                shap_values = self.shap_explainer.shap_values(fv, check_additivity=True)
                phi = np.array(shap_values[0] if not isinstance(shap_values, list) else shap_values[0][0], dtype=float)
                base = self.shap_explainer.expected_value
                base = float(base[0]) if isinstance(base, (list, np.ndarray)) else float(base)
            except TypeError:
                explanation = self.shap_explainer(fv)
                phi = np.array(explanation.values[0], dtype=float)
                base = float(explanation.base_values[0]) if hasattr(explanation, "base_values") else float(np.mean(self.model.predict(self.X_train_ref)))
    
            pred = float(self.model.predict(fv)[0])
            add_resid = abs((base + float(phi.sum())) - pred)
    
            # zero out the top-3 absolute attributions
            fv_drop = fv.copy()
            top_idx = np.argsort(-np.abs(phi))[:3]
            bg_means = pd.Series(bg_df.mean(), index=self.original_X_columns)
            for j in top_idx:
                col = self.original_X_columns[j]
                fv_drop.iloc[0, j] = float(bg_means[col])
            pred_drop = float(self.model.predict(fv_drop)[0])
            delta_pred = pred - pred_drop
            delta_attr = float(np.sum(phi[top_idx]))
    
            feature_contributions = list(zip(self.original_X_columns, phi))
            feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
            significant = [{
                'feature': feat,
                'contribution': float(contrib),
                'feature_value': float(fv[feat].iloc[0])
            } for feat, contrib in feature_contributions[:5] if abs(contrib) > 1e-6]
    
            # sanity log
            if 'genre_align' in fv.columns:
                try:
                    ga_val = float(fv['genre_align'].iloc[0])
                    ga_bg = float(bg_df['genre_align'].mean())
                    logger.info(f"[SHAP] genre_align instance={ga_val:.4f} | bg_mean={ga_bg:.4f}")
                except Exception:
                    pass
    
            return {
                'type': 'shap',
                'base': float(base),    
                'prediction': pred,
                'additivity_residual': float(add_resid),
                'ablation_delta_pred': float(delta_pred),
                'ablation_delta_attr_sum': float(delta_attr),
                'features': significant
            }
        except Exception as e:
            logger.warning(f"Could not generate SHAP explanation: {str(e)}")
            return None
        
    def generate_lime_explanation(self, recommendation, user_ratings_input, user_id=None):
        try:
            movieId = recommendation['movieId']
    
            # Build same fv as SHAP (shared logic)
            liked_movie_ids, valid_ratings = set(), []
            for title, rating in (user_ratings_input or []):
                mid = self.title_to_movie_id.get(title) if hasattr(self, "title_to_movie_id") else None
                if mid is not None:
                    liked_movie_ids.add(mid)
                    try:
                        valid_ratings.append(float(rating))
                    except Exception:
                        pass
    
            user_avg = float(np.mean(valid_ratings)) if valid_ratings else getattr(self, "global_avg_movie_rating", 3.5)
            user_count = len(valid_ratings)
            user_newness_pref = getattr(self, "median_year", 2000.0)
    
            est_factors = None
            try:
                if liked_movie_ids and hasattr(self, "find_similar_users") and hasattr(self, "ratings_df"):
                    sim_users = self.find_similar_users(liked_movie_ids, self.ratings_df, 4.0)
                    if getattr(self, "user_factors_df", None) is not None and not self.user_factors_df.empty:
                        valid_sim = self.user_factors_df.index.intersection(sim_users)
                        if len(valid_sim) > 0:
                            est_factors = self.user_factors_df.loc[valid_sim].mean(numeric_only=True)
            except Exception:
                pass
            if est_factors is None and getattr(self, "user_factors_df", None) is not None and not self.user_factors_df.empty:
                est_factors = self.user_factors_df.mean(numeric_only=True)
            if not isinstance(est_factors, pd.Series):
                est_factors = pd.Series(dtype=float)
    
            if movieId not in self.movie_features_df.index:
                return None
            mf = self.movie_features_df.loc[movieId]
    
            user_feats = {
                'user_avg_rating': user_avg,
                'user_num_ratings': float(user_count),
                'user_newness_pref': user_newness_pref,
                'user_genre_diversity': 0.0,
                'log_user_num_ratings': float(np.log1p(user_count))
            }
            for k, v in est_factors.items():
                user_feats[str(k)] = float(v)
    
            row = {}
            for col in self.original_X_columns:
                if col in mf.index:
                    row[col] = float(mf[col])
                elif col in user_feats:
                    row[col] = float(user_feats[col])
                else:
                    row[col] = 0.0
            fv = pd.Series(row, index=self.original_X_columns, dtype='float64')
    
            # Ensure LIME explainer exists
            if self.lime_explainer is None:
                self.lime_explainer = llt.LimeTabularExplainer(
                    training_data=self.X_train_ref.values,
                    feature_names=self.original_X_columns,
                    mode='regression',
                    discretize_continuous=True,
                    sample_around_instance=True,
                    random_state=42
                )
    
            return self._explain_with_lime(fv, num_features=5)
    
        except Exception as e:
            logger.warning(f"Could not generate LIME explanation: {str(e)}")
            return None
        
    def _predict_with_frozen_user(self, x_matrix, fixed_user_vals, fixed_cols):
        X = pd.DataFrame(x_matrix, columns=self.original_X_columns)
        X = X.astype('float64', copy=False)
        for c in fixed_cols:
            if c in X.columns:
                X[c] = float(fixed_user_vals.get(c, 0.0))
    
        # Recompute mf_dot if needed because item-side columns may have been perturbed
        uf_cols = [c for c in self.original_X_columns if c.startswith('uf_svd_')]
        if_cols = [c for c in self.original_X_columns if c.startswith('if_svd_')]
        if 'mf_dot' in self.original_X_columns and uf_cols and if_cols and set(if_cols).issubset(X.columns):
            u_vec = np.array([float(fixed_user_vals.get(c, 0.0)) for c in uf_cols], dtype=float)
            m_mat = X[if_cols].to_numpy(dtype=float, copy=False)
            X['mf_dot'] = (m_mat * u_vec).sum(axis=1)
    
        return self.model.predict(X)

    def _explain_with_lime(self, fv_row, num_features=5):
  
        # Identify columns to freeze
        freeze_cols = [c for c in self.original_X_columns
                       if c.startswith('user_') or c.startswith('uf_svd_')]
    
        fixed_vals = fv_row.reindex(self.original_X_columns).fillna(0.0)
    
        exp = self.lime_explainer.explain_instance(
            data_row=fv_row.reindex(self.original_X_columns).fillna(0.0).to_numpy(),
            predict_fn=lambda X: self._predict_with_frozen_user(X, fixed_vals, freeze_cols),
            num_features=num_features
        )
    
        # Map feature indices back to names
        fmap = exp.as_map()
        pairs = fmap[1] if 1 in fmap else next(iter(fmap.values()))
        out = []
        for idx, weight in pairs:
            feat = self.original_X_columns[idx]
            out.append({'feature': feat, 'contribution': float(weight),
                        'feature_value': float(fv_row.get(feat, 0.0))})
            
        # Sort by absolute contribution
        out.sort(key=lambda d: abs(d['contribution']), reverse=True)
        return {'type': 'lime', 'features': out[:num_features]}
        
    def generate_llm_explanation(self, recommendation, user_ratings_input=None):
        
        # Get OpenAI API key from environment variable
        api_key = os.environ.get('OPENAI_API_KEY')
        
        if not api_key:
            logger.warning("OpenAI API key not found, using placeholder explanation")
            return self._get_placeholder_explanation(recommendation)
        
        try:
            # Set up OpenAI client
            client = openai.OpenAI(api_key=api_key)
            
            # Build context about user's preferences
            user_context = ""
            if user_ratings_input:
                liked_movies = [title for title, rating in user_ratings_input if rating >= 4]
                if liked_movies:
                    user_context = f"The user has rated these movies highly: {', '.join(liked_movies[:3])}. "
            
            # Create a prompt for movie recommendation explanation
            prompt = f"""You are explaining why a movie recommendation system suggested a specific movie to a user. 

{user_context}Based on this, the system recommended: "{recommendation['title']}"

Write a brief, personalized explanation (2-3 sentences) for why this movie was recommended. Focus on:
- How it relates to their viewing preferences
- What makes this movie a good match
- Maintaining a polite and professional tone throughout your response
- Keeping responses brief and to-the-point, without any fluff text

All recommendations make sense as a movie the user is expected to like based on their preferences.

Explanation:"""

            # Call OpenAI API
            logger.debug(f"Sending prompt to OpenAI: {prompt}")
            response = client.chat.completions.create(
                model="gpt-5-nano-2025-08-07",
                messages=[
                    {"role": "system", "content": "You are a helpful movie recommendation explainer. Keep explanations brief and personalized."},
                    {"role": "user", "content": prompt}
                ],
            )
            
            explanation_text = response.choices[0].message.content.strip()
            
            logger.info(f"Generated OpenAI explanation for {recommendation['title']}")
            
            return {
                'type': 'llm',
                'content': explanation_text,
                'source': 'openai'
            }
            
        except Exception as e:
            logger.error(f"OpenAI API call failed: {str(e)}")
            # Fallback to placeholder
            return self._get_placeholder_explanation(recommendation)
    
    def _get_placeholder_explanation(self, recommendation):
        explanations = [
            f"Based on your viewing history, we think you'll enjoy '{recommendation['title']}' because it shares similar themes and style with movies you've rated highly.",
            f"'{recommendation['title']}' is recommended for you due to its strong ratings from users with similar preferences to yours.",
            f"Our analysis suggests '{recommendation['title']}' matches your taste profile, particularly in terms of genre preferences and rating patterns.",
            f"You might like '{recommendation['title']}' as it's popular among users who share your movie preferences and rating behavior.",
            f"'{recommendation['title']}' appears in your recommendations because it aligns with the characteristics of movies you typically enjoy."
        ]
        
        return {
            'type': 'llm',
            'content': random.choice(explanations),
            'source': 'placeholder'
        }
    
    #Get list of available movies for frontend autocomplete
    def get_available_movies(self, search_term=""):
        if not self.title_to_movie_id:
            return []
        
        movies = list(self.title_to_movie_id.keys())
        
        if search_term:
            search_term = search_term.lower()
            movies = [m for m in movies if search_term in m.lower()]
        
        return sorted(movies)[:20]  # Limit to 20 results
    
   
