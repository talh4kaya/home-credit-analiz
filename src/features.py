# src/features.py
import pandas as pd
import numpy as np
from sklearn import preprocessing

def generate_features(df):
    print("Derin kazıma (Categorical Encoding & 50+ Super Features) yapılıyor...")
    
    # --- 0. Ön Temizlik & Anomali Giderme ---
    df['days_employed'].replace(365243, np.nan, inplace=True)
    
    # --- 1. SÜPER ORANLAR (Finansal Domain Bilgisi) ---
    # Gelir ve Kredi İlişkileri
    df['credit_income_ratio'] = df['amt_credit'] / (df['amt_income_total'] + 1)
    df['annuity_income_ratio'] = df['amt_annuity'] / (df['amt_income_total'] + 1)
    df['credit_annuity_limit'] = df['amt_credit'] / (df['amt_annuity'] + 1)
    df['credit_goods_price_ratio'] = df['amt_credit'] / (df['amt_goods_price'] + 1)
    
    # Gelirin ne kadarı gerçekten harcanabilir? (Aile nüfusuna göre)
    df['income_per_person'] = df['amt_income_total'] / (df['cnt_fam_members'] + 1)
    df['income_per_child'] = df['amt_income_total'] / (df['cnt_children'] + 1)
    
    # Mal fiyatı ile kredi farkı (Peşinat gibi düşünülebilir)
    df['goods_price_minus_credit'] = df['amt_goods_price'] - df['amt_credit']
    
    # Ödeme Oranı (Faiz oranına işaret eder)
    df['payment_rate'] = df['amt_annuity'] / df['amt_credit']
    
    # --- 2. ZAMAN ÖZELLİKLERİ (Yaş, İş, Kayıt) ---
    df['age_years'] = df['days_birth'].abs() / 365
    df['employed_years'] = df['days_employed'].abs() / 365
    df['days_employed_pct'] = df['days_employed'] / df['days_birth']
    df['days_registration_pct'] = df['days_registration'] / df['days_birth']
    df['days_id_publish_pct'] = df['days_id_publish'] / df['days_birth']
    
    # İşe başladığında kaç yaşındaydı?
    df['age_at_employment'] = df['age_years'] - df['employed_years']
    
    # --- 3. HARİCİ KAYNAK ETKİLEŞİMLERİ (En Güçlü Özellikler) ---
    for col in ['ext_source_1', 'ext_source_2', 'ext_source_3']:
        df[col] = df[col].fillna(df[col].mean())

    df['ext_source_mean'] = df[['ext_source_1', 'ext_source_2', 'ext_source_3']].mean(axis=1)
    df['ext_source_std'] = df[['ext_source_1', 'ext_source_2', 'ext_source_3']].std(axis=1)
    df['ext_source_mult'] = df['ext_source_1'] * df['ext_source_2'] * df['ext_source_3']
    df['ext_source_1_2'] = df['ext_source_1'] * df['ext_source_2']
    df['ext_source_2_3'] = df['ext_source_2'] * df['ext_source_3']
    df['ext_source_1_3'] = df['ext_source_1'] * df['ext_source_3']
    
    # --- 4. BÖLGE VE SOSYAL ÇEVRE ---
    # Bölgenin zenginliği ile kişinin geliri orantılı mı?
    df['income_region_pop'] = df['amt_income_total'] * df['region_population_relative']
    df['population_region_age'] = df['region_population_relative'] * df['age_years']
    
    # Çevresindeki temerrüt durumu
    df['obs_30_cnt_social_circle'] = df['obs_30_cnt_social_circle'].fillna(0)
    df['def_30_cnt_social_circle'] = df['def_30_cnt_social_circle'].fillna(0)
    df['def_obs_ratio'] = df['def_30_cnt_social_circle'] / (df['obs_30_cnt_social_circle'] + 1)
    
    # --- 5. DÖKÜMAN FLAGLERİ (Toplamı) ---
    # Ne kadar çok döküman verdiyse bazen o kadar güvenilirdir, bazen de şüphelidir
    docs = [f for f in df.columns if 'FLAG_DOCUMENT' in f]
    df['document_count'] = df[docs].sum(axis=1)
    
    # --- 6. BUREAU VERİSİNDEN GELEN EKSTRA ÖZELLİKLER ---
    df['bureau_count'] = df['bureau_count'].fillna(0)
    df['total_debt'] = df['total_debt'].fillna(0)
    df['total_credit_limit'] = df['total_credit_limit'].fillna(0)
    df['active_loan_count'] = df['active_loan_count'].fillna(0)
    
    # Borçluluk ve Kullanım Oranları
    df['debt_to_income'] = df['total_debt'] / (df['amt_income_total'] + 1)
    df['credit_utilization'] = df['total_debt'] / (df['total_credit_limit'] + 1)
    df['debt_per_loan'] = df['total_debt'] / (df['bureau_count'] + 1)
    
    # --- 7. TELEFON VE İLETİŞİM ---
    df['phone_to_birth_ratio'] = df['days_last_phone_change'] / (df['days_birth'] + 1)
    df['phone_to_employ_ratio'] = df['days_last_phone_change'] / (df['days_employed'] + 1)

    # --- 8. KATEGORİK KAZIMA ---
    cat_cols = [col for col in df.columns if df[col].dtype == 'object']
    for col in cat_cols:
        lbl = preprocessing.LabelEncoder()
        df[col] = lbl.fit_transform(df[col].astype(str))
        
    # --- 9. TEMİZLİK VE SEÇİM ---
    # Sonsuz değerleri temizle
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True) # Basit imputasyon
    
    num_cols = df.select_dtypes(include=[np.number]).columns
    return df[num_cols]