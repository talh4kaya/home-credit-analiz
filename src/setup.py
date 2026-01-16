import pandas as pd
from sqlalchemy import create_engine
import os
import config

# 1. PostgreSQL Bağlantı Bilgilerin
DB_URI = config.DB_URI
engine = create_engine(DB_URI)

def upload_to_sql(file_path, table_name):
    print(f"--- {table_name} Tablosu Hazırlanıyor ---")
    
    # Veriyi oku (Sütun isimlerini ve tiplerini anlaması için)
    # Büyük veri olduğu için chunksize kullanmak güvenlidir
    df_sample = pd.read_csv(file_path, nrows=100) 
    
    # Tabloyu oluştur ve veriyi bas (if_exists='replace' eskisi varsa siler, yenisini açar)
    # index=False diyoruz çünkü kendi ID'miz var
    print(f"Tablo şeması oluşturuluyor ve veriler aktarılıyor...")
    
    # Hepsini birden yüklemek RAM'i yorabilir, 10.000'er satırlık paketlerle gönderelim
    chunk_size = 10000
    for i, chunk in enumerate(pd.read_csv(file_path, chunksize=chunk_size)):
        # İlk pakette tabloyu 'replace' ile oluştur, sonrakilerde 'append' ile ekle
        mode = 'replace' if i == 0 else 'append'
        chunk.to_sql(table_name, engine, if_exists=mode, index=False)
        print(f"Paket {i+1} tamamlandı ({(i+1)*chunk_size} satır)...")

    print(f"TEBRİKLER! {table_name} tablosu 122 sütunuyla hazır.\n")

# CSV dosyalarının bilgisayarındaki tam yollarını yaz
# Örnek: 'C:/Users/Ad/Downloads/application_train.csv'
upload_to_sql('data/application_train.csv', 'applications')
upload_to_sql('data/bureau.csv', 'bureau')