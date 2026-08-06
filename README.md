# Federated Learning - Skin Lesion Classification Workshop

## 🎯 Git Branches

Workshop ini menggunakan struktur **multi-branch** untuk memudahkan peserta:

| Branch | Deskripsi | Untuk Peserta |
|--------|-----------|---------------|
| `main` | Semua code (server + clients + centralized) | Instructor / Full View |
| `client_0` | Client 0 saja + centralized training | Peserta Client 0 |
| `client_1` | Client 1 saja + centralized training | Peserta Client 1 |

### 🔄 Cara Clone per Branch

**Untuk Peserta Client 0:**
```bash
git clone -b client_0 <repo_url>
```

**Untuk Peserta Client 1:**
```bash
git clone -b client_1 <repo_url>
```

**Untuk Instructor (Semua data):**
```bash
git clone <repo_url>
```

---

## 📁 Struktur Folder

### MAIN Branch (Full)
```
repo/
├── centralized_training_compact.ipynb  # Training gabungan 2 client
├── server/                    # FL Server (Aggregator)
├── client_0/                  # Client 0 data + FL code
├── client_1/                  # Client 1 data + FL code
└── test_data/                 # Test set (250 samples)
```

### CLIENT_0 Branch
```
repo/
├── centralized_training_client0.ipynb  # Training lokal client 0
├── client.py                  # FL client script
├── dataset_loader.py
├── networks/
├── data/                      # 500 samples (70% Normal)
└── test_data/                 # Test set (250 samples)
```

### CLIENT_1 Branch
```
repo/
├── centralized_training_client1.ipynb  # Training lokal client 1
├── client.py                  # FL client script
├── dataset_loader.py
├── networks/
├── data/                      # 700 samples (36% Normal)
└── test_data/                 # Test set (250 samples)
```

## 📊 Data Distribution (Non-IID)

| Client | Samples | Normal | Abnormal |
|--------|---------|--------|----------|
| Client 0 | 500 | 350 (70%) | 150 (30%) |
| Client 1 | 700 | 250 (36%) | 450 (64%) |
| Test Set | 250 | 125 (50%) | 125 (50%) |

---

## 🎓 Google Colab Instructions

Setelah git clone di Colab:
1. **Centralized Training**: Langsung run notebook `centralized_training_*.ipynb`
2. Path sudah otomatis benar karena menggunakan relative path
3. Tidak perlu ubah apapun, tinggal run cell by cell

**Contoh di Colab:**
```python
# Clone repo
!git clone -b client_0 <repo_url>
%cd repo_name

# Langsung run notebook!
```

---

## 🚀 Cara Menjalankan FL

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Jalankan Server (Terminal 1)
```bash
cd server
python app.py --n_classes 2 --no_time_based --count_based --expected_clients 2
```

### 3. Jalankan Client 0 (Terminal 2)
```bash
cd client_0
python client.py --data_path ./data --server_url http://localhost:5000
```

### 4. Jalankan Client 1 (Terminal 3)
```bash
cd client_1
python client.py --data_path ./data --server_url http://localhost:5000
```

## 📋 Keterangan

- **Non-IID Data**: Client 0 memiliki lebih banyak data Normal, Client 1 lebih banyak Abnormal
- **Model**: EfficientNet-B0 dengan pretrained ImageNet
- **Task**: Binary Classification (Normal vs Abnormal skin lesion)
