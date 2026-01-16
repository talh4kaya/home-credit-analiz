# src/ingest.py
import pandas as pd
from sqlalchemy import create_engine
import config

def load_data():
    engine = create_engine(config.DB_URI)
    
    # İki tabloyu (applications ve bureau) SK_ID_CURR üzerinden birleştiriyoruz
    # bureau tablosundan "kişinin geçmişteki toplam kredi sayısı" bilgisini çekiyoruz
    query = """
    SELECT 
        a.*, 
        b.bureau_count,
        b.total_debt,
        b.total_credit_limit,
        b.active_loan_count
    FROM applications a
    LEFT JOIN (
        SELECT 
            "SK_ID_CURR", 
            COUNT("SK_ID_BUREAU") as bureau_count,
            SUM("AMT_CREDIT_SUM_DEBT") as total_debt,
            SUM("AMT_CREDIT_SUM") as total_credit_limit,
            SUM(CASE WHEN "CREDIT_ACTIVE" = 'Active' THEN 1 ELSE 0 END) as active_loan_count
        FROM bureau 
        GROUP BY "SK_ID_CURR"
    ) b ON a."SK_ID_CURR" = b."SK_ID_CURR"
    """
    print("SQL sorgusu çalıştırılıyor, veriler çekiliyor...")
    df = pd.read_sql(query, engine)
    print(f"Veri çekildi! Satır sayısı: {len(df)}")
    # Sütun isimlerini küçük harfe çevirelim (features.py vs. küçük harf bekliyor)
    df.columns = [c.lower() for c in df.columns]
    return df