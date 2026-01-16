
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import ingest
import features
import train
import config

if __name__ == "__main__":
    # 1. Veriyi çek
    df = ingest.load_data()
    
    # 2. Kazıma (Feature Engineering)
    df = features.generate_features(df)
    
    # 3. Folds oluştur
    df = train.create_folds(df)
    
    # 4. Eğitim başlasın
    all_aucs = []
    for f in range(config.FOLDS):
        auc_score, model = train.run_fold(df, fold=f)
        all_aucs.append(auc_score)
        
    print(f"\n--- FINAL SONUÇ ---")
    print(f"Ortalama AUC: {sum(all_aucs)/len(all_aucs):.4f}")