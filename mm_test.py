# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
import patsy

# =========================================================
# 1) Simulation d'un dataset avec MCAR, MAR, MNAR
# =========================================================

def simulate_dataset(n=4000, seed=42,
                     p_mcar=0.25,                 # taux moyen de manquants pour MCAR
                     p_mar_base=0.10, p_mar_slope=3.5,  # paramètres MAR: prob. manquance = sigmoid(a + b*X1)
                     p_mnar_base=0.05, p_mnar_slope=3.5 # paramètres MNAR: prob. manquance = sigmoid(a + b*Y)
                    ):
    """
    Génère:
      - 4 covariables observées sans NA: X1 (num), X2 (num), X3 (cat), X4 (binaire)
      - 3 colonnes cibles: Y_MCAR, Y_MAR, Y_MNAR avec manquants selon leur mécanisme
    """
    rng = np.random.default_rng(seed)

    # Covariables (sans NA)
    X1 = rng.normal(0, 1, n)                         # numérique
    X2 = 0.5 * X1 + rng.normal(0, 1, n)              # numérique corrélée
    X3 = rng.choice(["A", "B", "C"], size=n, p=[0.4, 0.4, 0.2])  # catégorielle
    X4 = rng.binomial(1, 0.35, size=n)               # binaire

    # Variables "pleines" (avant masquage)
    eps = rng.normal(0, 1, n)
    Y_base = 1.2*X1 - 0.8*X2 + 0.5*(X4) + eps
    Y_MCAR_full = Y_base + rng.normal(0, 0.5, n)
    Y_MAR_full  = Y_base + rng.normal(0, 0.5, n)
    Y_MNAR_full = Y_base + rng.normal(0, 0.5, n)

    # MCAR: tirage uniforme
    miss_mcar = rng.binomial(1, p_mcar, size=n).astype(bool)

    # MAR: dépend de X1 (observé) via lien logit
    def sigmoid(z): return 1/(1+np.exp(-z))
    logit0 = np.log(p_mar_base/(1-p_mar_base))
    p_mar = sigmoid(logit0 + p_mar_slope * (X1 / X1.std()))
    miss_mar = rng.uniform(0, 1, n) < p_mar

    # MNAR: dépend de la valeur de Y elle-même (non observée)
    logit1 = np.log(p_mnar_base/(1-p_mnar_base))
    z_mnar = (Y_MNAR_full - Y_MNAR_full.mean()) / Y_MNAR_full.std()
    p_mnar = sigmoid(logit1 + p_mnar_slope * z_mnar)
    miss_mnar = rng.uniform(0, 1, n) < p_mnar

    # Appliquer les masques
    Y_MCAR = Y_MCAR_full.copy().astype(float)
    Y_MAR  = Y_MAR_full.copy().astype(float)
    Y_MNAR = Y_MNAR_full.copy().astype(float)
    Y_MCAR[miss_mcar] = np.nan
    Y_MAR[miss_mar]   = np.nan
    Y_MNAR[miss_mnar] = np.nan

    df = pd.DataFrame({
        "X1": X1,
        "X2": X2,
        "X3": pd.Categorical(X3),
        "X4": X4.astype(int),
        "Y_MCAR": Y_MCAR,
        "Y_MAR": Y_MAR,
        "Y_MNAR": Y_MNAR
    })

    truth = {"Y_MCAR": "MCAR", "Y_MAR": "MAR", "Y_MNAR": "MNAR"}
    return df, truth


# =========================================================
# 2) Fonctions de test (p-values pour H0=MCAR)
# =========================================================

def logistic_mcar_test(df: pd.DataFrame, target_col: str, covariates: list):
    """
    Régression logistique du statut de manquance R (1=observé, 0=manquant) ~ covariates
    p-value du test LR (modèle plein vs nul)
    """
    data = df.copy()
    data["_R_"] = (~data[target_col].isna()).astype(int)

    # Retirer lignes avec NA dans les covariables
    Xc = data[covariates]
    mask = ~Xc.isna().any(axis=1)
    data = data.loc[mask, ["_R_"] + covariates]

    # Encodage patsy (C() pour catégorielles)
    rhs = " + ".join([f"C({c})" if (data[c].dtype=='object' or str(data[c].dtype).startswith('category')) else c
                      for c in covariates])
    y, X = patsy.dmatrices(f"_R_ ~ {rhs}", data, return_type='dataframe')

    model_full = sm.Logit(y, X).fit(disp=False, maxiter=200)
    model_null = sm.Logit(y, np.ones((len(y), 1))).fit(disp=False, maxiter=200)

    lr_stat = 2 * (model_full.llf - model_null.llf)
    df_lr = (X.shape[1] - 1)
    p_value = stats.chi2.sf(lr_stat, df_lr)

    try:
        auc = roc_auc_score(y, model_full.predict(X))
    except Exception:
        auc = np.nan

    return {"p_value": float(p_value), "auc": float(auc), "n": int(len(y))}


def univariate_mcar_screen(df: pd.DataFrame, target_col: str, covariates: list):
    """
    Criblage univarié:
      - Numérique: t-test de Welch (observé vs manquant)
      - Catégoriel: chi2 d'indépendance
    Agrégation: p_min après ajustement Holm-Bonferroni
    """
    R = (~df[target_col].isna()).astype(int)
    out = []
    for c in covariates:
        x = df[c]
        valid = ~x.isna()
        x = x[valid]; r = R[valid]
        if (x.dtype=='object') or str(x.dtype).startswith('category'):
            tbl = pd.crosstab(r, x)
            if tbl.shape[0] == 2 and tbl.shape[1] > 1:
                chi2, p, dof, _ = stats.chi2_contingency(tbl)
                out.append((c, 'chi2', chi2, dof, p))
            else:
                out.append((c, 'chi2', np.nan, np.nan, np.nan))
        else:
            g1 = x[r==1].dropna()
            g0 = x[r==0].dropna()
            if len(g1)>2 and len(g0)>2:
                t, p = stats.ttest_ind(g1, g0, equal_var=False, nan_policy='omit')
                out.append((c, 't-Welch', t, 1, p))
            else:
                out.append((c, 't-Welch', np.nan, np.nan, np.nan))

    res = pd.DataFrame(out, columns=['variable', 'test', 'stat', 'df_or_note', 'p_raw'])
    tmp = res.dropna(subset=['p_raw']).sort_values('p_raw').reset_index(drop=True)
    m = len(tmp)
    holm_vals = []
    for i, p in enumerate(tmp['p_raw'], start=1):
        holm_vals.append(min(1.0, (m - i + 1) * p))
    if m > 0:
        tmp['p_holm'] = holm_vals
        res = res.merge(tmp[['variable','p_holm']], on='variable', how='left')
        p_min_holm = res['p_holm'].min(skipna=True)
    else:
        p_min_holm = np.nan
    return {"p_value": float(p_min_holm) if pd.notna(p_min_holm) else np.nan, "details": res}


def permutation_mcar_test(df: pd.DataFrame, target_col: str, covariates: list,
                          n_perm: int = 200, random_state: int = 0):
    """
    Test non paramétrique par permutation:
      - Classifieur RF pour prédire R à partir des covariables
      - AUC CV (5-fold) observée vs distribution sous H0 (permutations)
    p-value unilatérale = proportion des AUC permutées >= AUC observée
    """
    rng = np.random.default_rng(random_state)
    data = df.copy()
    y = (~data[target_col].isna()).astype(int).values
    X = data[covariates]
    mask = ~X.isna().any(axis=1)
    X = X.loc[mask]; y = y[mask]

    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    preproc = ColumnTransformer([
        ('num', StandardScaler(with_mean=False), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ], remainder='drop')

    clf = Pipeline([
        ('prep', preproc),
        ('rf', RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=random_state))
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    def cv_auc(labels):
        aucs = []
        for tr, te in cv.split(X, labels):
            clf.fit(X.iloc[tr], labels[tr])
            prob = clf.predict_proba(X.iloc[te])[:,1]
            aucs.append(roc_auc_score(labels[te], prob))
        return float(np.mean(aucs))

    auc_obs = cv_auc(y)
    perm_aucs = []
    for _ in range(n_perm):
        y_perm = rng.permutation(y)
        perm_aucs.append(cv_auc(y_perm))
    perm_aucs = np.array(perm_aucs)
    p_value = (np.sum(perm_aucs >= auc_obs) + 1) / (len(perm_aucs) + 1)
    return {"p_value": float(p_value), "auc": float(auc_obs), "n": int(len(y))}


def hotelling_t2_mcar_numeric(df: pd.DataFrame, target_col: str, numeric_covariates: list):
    """
    Hotelling T² sur les covariables numériques: compare les moyennes (R=1 vs R=0).
    p-value via transformation en F.
    """
    from scipy.stats import f
    data = df[numeric_covariates + [target_col]].dropna(subset=numeric_covariates, how='any').copy()
    R = (~data[target_col].isna()).astype(int)
    X = data[numeric_covariates].values
    X1 = X[R==1]; X0 = X[R==0]
    n1, p = X1.shape
    n0, _ = X0.shape
    # conditions minimales
    if n1 < (p+2) or n0 < (p+2):
        return {"p_value": np.nan, "note": "Groupes trop petits/instables pour Hotelling T²"}
    xbar1 = X1.mean(axis=0)
    xbar0 = X0.mean(axis=0)
    S1 = np.cov(X1, rowvar=False)
    S0 = np.cov(X0, rowvar=False)
    Spooled = ((n1-1)*S1 + (n0-1)*S0) / (n1 + n0 - 2)
    diff = (xbar1 - xbar0).reshape(-1,1)
    T2 = (n1*n0/(n1+n0)) * float(diff.T @ np.linalg.pinv(Spooled) @ diff)
    df1 = p
    df2 = n1 + n0 - p - 1
    Fstat = (df2 * T2) / (df1 * (n1 + n0 - 2))
    pval = 1 - f.cdf(Fstat, df1, df2)
    return {"p_value": float(pval), "T2": float(T2), "F": float(Fstat), "df1": int(df1), "df2": int(df2)}


# =========================================================
# 3) Orchestrateur: une ligne par test, une colonne par cible
# =========================================================

def run_all_tests_on_targets(df: pd.DataFrame, target_cols: list, covariates_full: list,
                             alpha=0.05, n_perm=200, random_state=0):
    """
    Exécute les 4 familles de tests pour chaque colonne cible.
    Retourne un DataFrame avec p-values + décision (rej./n.s.).
    """
    # Covariables numériques pour Hotelling
    num_covs = [c for c in covariates_full if pd.api.types.is_numeric_dtype(df[c])]

    def cell(p):
        if pd.isna(p): return "NA"
        return f"p={p:.3g} {'(rej.)' if p<alpha else '(n.s.)'}"

    results = {"Test": ["Logistic LR", "Univarié Holm", "Permutation RF", "Hotelling T²"]}

    for tgt in target_cols:
        # 1) Logistic
        r1 = logistic_mcar_test(df, tgt, covariates_full)
        # 2) Univarié
        r2 = univariate_mcar_screen(df, tgt, covariates_full)
        # 3) Permutation RF (coûteux: ajustez n_perm au besoin)
        r3 = permutation_mcar_test(df, tgt, covariates_full, n_perm=n_perm, random_state=random_state)
        # 4) Hotelling (numériques uniquement)
        r4 = hotelling_t2_mcar_numeric(df, tgt, num_covs) if len(num_covs)>0 else {"p_value": np.nan}

        results[tgt] = [cell(r1["p_value"]), cell(r2["p_value"]), cell(r3["p_value"]), cell(r4["p_value"])]

    summary = pd.DataFrame(results).set_index("Test")
    return summary


# =========================================================
# 4) Exemple reproductible
# =========================================================

if __name__ == "__main__":
    # 4.1 Génération du dataset
    df, truth = simulate_dataset(n=4000, seed=7)
    target_cols = ["Y_MCAR", "Y_MAR", "Y_MNAR"]
    covariates   = ["X1", "X2", "X3", "X4"]  # observées sans NA

    # 4.2 Lancement des tests
    #    - Pour exécution rapide en notebook, mettez n_perm=30..100
    #    - Pour une p-value plus stable, augmentez (200..1000), mais ce sera plus long.
    summary = run_all_tests_on_targets(df, target_cols, covariates,
                                       alpha=0.05, n_perm=100, random_state=11)

    # 4.3 Ajout d'une ligne "vérité terrain" (mécanisme réel simulé)
    truth_row = {k: truth.get(k, "") for k in target_cols}
    truth_row_name = "Vérité (mécanisme)"
    truth_df = pd.DataFrame([truth_row], index=[truth_row_name])

    final_table = pd.concat([truth_df, summary], axis=0)

    # 4.4 Sorties
    print("\n=== Tableau de synthèse ===")
    print(final_table)
    # Sauvegarde optionnelle
    final_table.to_csv("resultats_tests_mcar_mar_mnar.csv", encoding="utf-8")
    df.to_csv("dataset_simule.csv", index=False, encoding="utf-8")

"""
Interprétation du tableau final

Chaque cellule contient la p-value et la décision au seuil 5 % :

(rej.) : rejet de l’hypothèse MCAR pour la colonne → mécanisme non-MCAR (donc MAR ou MNAR).

(n.s.) : non-significatif → pas d’évidence contre MCAR (à interpréter avec prudence).

La première ligne “Vérité (mécanisme)” rappelle le mécanisme simulé pour chaque colonne (MCAR / MAR / MNAR).
"""