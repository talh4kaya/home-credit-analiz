# src/train.py
import pandas as pd
from sklearn import model_selection
from sklearn import metrics
import lightgbm as lgb
import config

def run_fold(df, fold):
    # 1. Veriyi eğitim ve doğrulama olarak böl
    df_train = df[df.kfold != fold].reset_index(drop=True)
    df_valid = df[df.kfold == fold].reset_index(drop=True)
    
    # 2. X (özellikler) ve y (hedef) ayır
    # 'sk_id_curr' ve 'kfold' gibi eğitimde kullanılmayacak sütunları atıyoruz
    x_train = df_train.drop([config.TARGET, "sk_id_curr", "kfold"], axis=1)
    y_train = df_train[config.TARGET].values
    
    x_valid = df_valid.drop([config.TARGET, "sk_id_curr", "kfold"], axis=1)
    y_valid = df_valid[config.TARGET].values
    
    # 3. Modeli kur (Optimize edilmiş hiperparametreler)
    clf = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.02,
        num_leaves=34,
        max_depth=8,
        colsample_bytree=0.949,
        subsample=0.871,
        max_bin=250,
        reg_alpha=0.041,
        reg_lambda=0.073,
        min_split_gain=0.022,
        min_child_weight=39.3,
        random_state=42,
        n_jobs=-1
    )
    
    # 4. Eğit (Early Stopping ve Sessiz Mod eklendi)
    clf.fit(x_train, y_train, 
            eval_set=[(x_valid, y_valid)],
            eval_metric="auc",
            callbacks=[
                lgb.early_stopping(stopping_rounds=200),
                lgb.log_evaluation(period=100) # Log 100 iterasyonda bir
            ])
    
    # 5. Tahmin yap ve Detaylı Metrikler
    preds_proba = clf.predict_proba(x_valid)[:, 1]
    preds_binary = (preds_proba > 0.5).astype(int)
    
    auc = metrics.roc_auc_score(y_valid, preds_proba)
    acc = metrics.accuracy_score(y_valid, preds_binary)
    f1 = metrics.f1_score(y_valid, preds_binary)
    conf_mat = metrics.confusion_matrix(y_valid, preds_binary)
    
    print(f"\n===== FOLD {fold} DETAYLI SONUÇLARI =====")
    print(f"AUC: {auc:.4f} | Accuracy: {acc:.4f} | F1: {f1:.4f}")
    print(f"Confusion Matrix (TN, FP, FN, TP):\n{conf_mat}")
    
    # Sadece ilk fold için Detaylı Hata Analizi ve Feature Importance
    if fold == 0:
        # --- FEATURE IMPORTANCE ---
        importance_df = pd.DataFrame({
            'feature': x_train.columns,
            'importance': clf.feature_importances_
        }).sort_values(by='importance', ascending=False)
        
        print("\n--- [Fold 0] EN ETKİLİ 20 ÖZELLİK (Süper Özellikler Dahil) ---")
        print(importance_df.head(20))
        
        # --- HATA ANALİZİ ---
        print("\n--- [Fold 0] HATA ANALİZİ: Model Nerede Yanılıyor? ---")
        analyze_errors(x_valid, y_valid, preds_binary, preds_proba)
    
    return auc, clf

def analyze_errors(x_valid, y_true, y_pred, y_proba):
    import numpy as np
    
    # DataFrame'e çevirelim analizi kolaylaştırmak için
    df_err = x_valid.copy()
    df_err['target_real'] = y_true
    df_err['target_pred'] = y_pred
    df_err['prob'] = y_proba
    
    # Durumları belirle
    # False Positive (FP): Gerçekte ödeyecek (0), Model Batacak dedi (1)
    fp_mask = (df_err['target_real'] == 0) & (df_err['target_pred'] == 1)
    
    # False Negative (FN): Gerçekte battı (1), Model Öder dedi (0) -> BANKA İÇİN EN RİSKLİ
    fn_mask = (df_err['target_real'] == 1) & (df_err['target_pred'] == 0)
    
    print(f"\n1. FALSE NEGATIVES (Modelin kaçırdığı batıklar): {fn_mask.sum()} adet")
    print("   -> Bu müşterilerin ortak özellikleri (Ortalama):")
    if fn_mask.sum() > 0:
        print(df_err[fn_mask][['ext_source_mean', 'debt_to_income', 'age_years', 'credit_income_ratio', 'prob']].mean())
    
    print(f"\n2. FALSE POSITIVES (Modelin yanlışlıkla reddettikleri): {fp_mask.sum()} adet")
    print("   -> Bu müşterilerin ortak özellikleri (Ortalama):")
    if fp_mask.sum() > 0:
        print(df_err[fp_mask][['ext_source_mean', 'debt_to_income', 'age_years', 'credit_income_ratio', 'prob']].mean())
        
    print("\n3. DOĞRU BİLİNENLER (Referans için):")
    print(df_err[df_err['target_real'] == df_err['target_pred']][['ext_source_mean', 'debt_to_income', 'age_years', 'credit_income_ratio', 'prob']].mean())
    print("------------------------------------------------------\n")

def create_folds(df):
    """
    Abhishek Thakur'un StratifiedKFold yapısı. 
    Verideki hedef (target) dengesini tüm katlarda korur.
    """
    df["kfold"] = -1
    # Veriyi karıştırıyoruz
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    y = df[config.TARGET].values
    kf = model_selection.StratifiedKFold(n_splits=config.FOLDS)
    
    for f, (t_, v_) in enumerate(kf.split(X=df, y=y)):
        df.loc[v_, 'kfold'] = f
    return df