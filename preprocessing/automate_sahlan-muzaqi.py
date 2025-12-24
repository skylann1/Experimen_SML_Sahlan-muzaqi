import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    """Fungsi untuk membaca data mentah"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File {path} tidak ditemukan!")
    
    df = pd.read_csv(path)
    print(f"[INFO] Data loaded. Shape awal: {df.shape}")
    return df

def preprocessing(df):
    """Fungsi membersihkan data (Logic sama dengan Notebook)"""
    
    # 1. Drop Duplicates
    initial_rows = df.shape[0]
    df = df.drop_duplicates()
    print(f"[INFO] Drop duplicates: {initial_rows} -> {df.shape[0]} baris.")
    
    # 2. Encoding Categorical Data
    # Kita pakai LabelEncoder sederhana agar kolom tidak meledak jumlahnya
    if 'gender' in df.columns:
        le = LabelEncoder()
        df['gender'] = le.fit_transform(df['gender'])
        print("[INFO] Kolom 'gender' encoded.")
        
    if 'smoking_history' in df.columns:
        le = LabelEncoder()
        df['smoking_history'] = le.fit_transform(df['smoking_history'])
        print("[INFO] Kolom 'smoking_history' encoded.")
        
    return df

def save_data(df, output_path):
    """Fungsi menyimpan data bersih"""
    # Buat folder jika belum ada
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Data bersih tersimpan di: {output_path}")

if __name__ == "__main__":
    # --- KONFIGURASI PATH (Sesuaikan dengan folder laptop lu) ---
    
    # Asumsi: script ini dijalankan dari root repository
    INPUT_FILE = '../diabetes_prediction_dataset.csv' 
    OUTPUT_FILE = './diabetes_prediction_dataset_preprocessing.csv'
    
    print("--- START AUTOMATION ---")
    
    # Jalankan pipeline
    try:
        data = load_data(INPUT_FILE)
        clean_data = preprocessing(data)
        save_data(clean_data, OUTPUT_FILE)
    except Exception as e:
        print(f"[ERROR] Terjadi kesalahan: {e}")
        
    print("--- FINISHED ---")