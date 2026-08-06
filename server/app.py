"""
FL Server - REST API untuk Federated Learning
"""
import os
import io
import copy
import torch
import logging
from flask import Flask, request, jsonify, send_file
from datetime import datetime

app = Flask(__name__)

# ======================= LOGGING SETUP =======================
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Setup logging ke file dan console
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'server.log'), encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('FL_Server')

# ======================= CONFIG =======================
MODEL_DIR = "models"
GLOBAL_MODEL_PATH = os.path.join(MODEL_DIR, "global_model.pth")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
N_CLASSES = 2  # Binary Classification: Normal vs Abnormal

# Test data path - SAME AS CENTRALIZED TRAINING for fair comparison
# Format: folder dengan labels.csv dan images/
TEST_DATA_DIR = "D:/FL Tester/Dataset/ISIC_2019_Test_Binary"

# ======================= STATE =======================
# Menyimpan state FL
fl_state = {
    "current_round": 0,
    "registered_clients": {},
    "received_weights": {},
    "client_data_sizes": {},
    "is_aggregating": False,
    "min_clients_for_aggregation": 1,  # Minimum client untuk agregasi
    "auto_aggregate": True,
    # Aggregation triggers (keduanya opsional, bisa aktif bersamaan)
    "use_time_based": True,  # Agregasi setelah wait_time detik
    "use_count_based": False,  # Agregasi saat expected_clients tercapai
    "aggregation_wait_time": 30,  # Detik menunggu (jika time_based aktif)
    "expected_clients": None,  # Jumlah client target (jika count_based aktif)
    "first_upload_time": None,
    # Best model tracking
    "best_bacc": 0.0,  # Best balanced accuracy
    "best_round": -1,  # Round dengan best model
    "evaluation_history": [],  # History evaluasi tiap round
}

# Storage untuk chunked uploads
chunked_uploads = {}

# Background thread untuk time-based aggregation
aggregation_timer = None

# ======================= HELPER FUNCTIONS =======================
def load_global_model():
    """Load model global dari file"""
    if os.path.exists(GLOBAL_MODEL_PATH):
        return torch.load(GLOBAL_MODEL_PATH, map_location='cpu')
    return None

def save_global_model(state_dict):
    """Simpan model global ke file"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(state_dict, GLOBAL_MODEL_PATH)
    # Backup dengan timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(MODEL_DIR, f"global_model_{timestamp}.pth")
    torch.save(state_dict, backup_path)

def fedavg(weights_list, data_sizes):
    """
    FedAvg: Weighted average berdasarkan jumlah data
    """
    if not weights_list:
        return None
    
    total_size = sum(data_sizes)
    w_avg = copy.deepcopy(weights_list[0])
    
    for key in w_avg.keys():
        w_avg[key] = w_avg[key] * (data_sizes[0] / total_size)
        for i in range(1, len(weights_list)):
            w_avg[key] += weights_list[i][key] * (data_sizes[i] / total_size)
    
    return w_avg


def schedule_aggregation():
    """Schedule aggregation setelah wait_time detik"""
    global aggregation_timer
    import threading
    
    wait_time = fl_state["aggregation_wait_time"]
    
    # Cancel timer sebelumnya jika ada
    if aggregation_timer is not None:
        aggregation_timer.cancel()
    
    def do_timed_aggregation():
        global aggregation_timer
        num_clients = len(fl_state["received_weights"])
        if num_clients >= fl_state["min_clients_for_aggregation"]:
            logger.info(f"⏰ Time-based aggregation triggered! ({num_clients} clients)")
            do_aggregation()
        aggregation_timer = None
    
    aggregation_timer = threading.Timer(wait_time, do_timed_aggregation)
    aggregation_timer.start()
    logger.info(f"⏱️ Aggregation scheduled in {wait_time} seconds...")


# ======================= EVALUATION FUNCTIONS =======================

def load_test_dataset():
    """Load test dataset (format sama dengan client: labels.csv + images/)"""
    import pandas as pd
    from PIL import Image
    from torchvision import transforms
    from torch.utils.data import Dataset, DataLoader
    
    class TestDataset(Dataset):
        def __init__(self, data_dir, transform=None):
            self.data_dir = data_dir
            self.transform = transform
            self.samples = []
            
            csv_path = os.path.join(data_dir, 'labels.csv')
            images_dir = os.path.join(data_dir, 'images')
            
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"labels.csv not found in {data_dir}")
            
            df = pd.read_csv(csv_path)
            
            for _, row in df.iterrows():
                img_path = os.path.join(images_dir, row['filename'])
                if os.path.exists(img_path):
                    self.samples.append((img_path, int(row['label'])))
        
        def __len__(self):
            return len(self.samples)
        
        def __getitem__(self, idx):
            img_path, label = self.samples[idx]
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
    
    # Transform yang SAMA dengan Centralized Training untuk fair comparison
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = TestDataset(TEST_DATA_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    return loader, len(dataset)


def evaluate_model(state_dict, n_classes):
    """
    Evaluasi model pada test dataset
    Returns: dict dengan metrics
    """
    import random
    import numpy as np
    import torch.nn.functional as F
    
    # ============================================
    # REPRODUCIBILITY - Same seed as Centralized
    # ============================================
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Cek apakah test data tersedia
    csv_path = os.path.join(TEST_DATA_DIR, 'labels.csv')
    if not os.path.exists(csv_path):
        logger.warning(f"Test data not found: {csv_path}. Skipping evaluation.")
        return None
    
    try:
        # Import model architecture
        import sys
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'FedIIC'))
        from networks.networks import efficientb0
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        model = efficientb0(n_classes=n_classes, args=None)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        
        # Load test data
        test_loader, test_size = load_test_dataset()
        logger.info(f"Evaluating on {test_size} test samples...")
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                _, logits = model(images)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Calculate metrics
        accuracy = np.mean(all_preds == all_labels)
        
        # Per-class recall untuk balanced accuracy
        recall_per_class = []
        for c in range(n_classes):
            mask = all_labels == c
            if np.sum(mask) > 0:
                recall_c = np.sum((all_preds == c) & mask) / np.sum(mask)
                recall_per_class.append(recall_c)
        
        balanced_accuracy = np.mean(recall_per_class) if recall_per_class else 0.0
        
        # Confusion matrix
        conf_matrix = np.zeros((n_classes, n_classes), dtype=int)
        for true, pred in zip(all_labels, all_preds):
            conf_matrix[true][pred] += 1
        
        return {
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_accuracy),
            "confusion_matrix": conf_matrix.tolist(),
            "test_size": test_size
        }
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def save_best_model(state_dict, round_num, bacc):
    """Simpan model sebagai best model"""
    torch.save(state_dict, BEST_MODEL_PATH)
    
    # Simpan info best model
    info_path = os.path.join(MODEL_DIR, "best_model_info.txt")
    with open(info_path, 'w') as f:
        f.write(f"Best Model Information\n")
        f.write(f"=" * 40 + "\n")
        f.write(f"Round: {round_num}\n")
        f.write(f"Balanced Accuracy: {bacc*100:.4f}%\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
    
    logger.info(f"🏆 New best model saved! BACC: {bacc*100:.2f}%")

# ======================= API ENDPOINTS =======================

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "round": fl_state["current_round"]})


@app.route('/register', methods=['POST'])
def register_client():
    """
    Client mendaftar ke server
    Request: {"client_id": "hospital_a", "data_size": 1500}
    """
    data = request.json
    client_id = data.get("client_id")
    data_size = data.get("data_size", 0)
    
    if not client_id:
        return jsonify({"error": "client_id required"}), 400
    
    fl_state["registered_clients"][client_id] = {
        "registered_at": datetime.now().isoformat(),
        "data_size": data_size,
        "last_seen": datetime.now().isoformat()
    }
    
    logger.info(f"Client '{client_id}' registered with {data_size} samples")
    
    return jsonify({
        "status": "registered",
        "client_id": client_id,
        "current_round": fl_state["current_round"]
    })


@app.route('/model/download', methods=['GET'])
def download_model():
    """
    Client download model global
    Returns: File model (.pth)
    """
    if not os.path.exists(GLOBAL_MODEL_PATH):
        return jsonify({"error": "No global model available"}), 404
    
    client_id = request.args.get("client_id", "unknown")
    logger.info(f"Client '{client_id}' downloading global model (round {fl_state['current_round']})")
    
    return send_file(
        GLOBAL_MODEL_PATH,
        mimetype='application/octet-stream',
        as_attachment=True,
        download_name=f'global_model_round_{fl_state["current_round"]}.pth'
    )


@app.route('/model/upload', methods=['POST'])
def upload_weights():
    """
    Client upload weights setelah local training
    Request: multipart/form-data dengan file weights dan metadata
    Supports compressed (gzip) weights
    """
    import gzip
    
    client_id = request.form.get("client_id")
    data_size = int(request.form.get("data_size", 0))
    round_num = int(request.form.get("round", 0))
    is_compressed = request.form.get("compressed", "false") == "true"
    
    if not client_id:
        return jsonify({"error": "client_id required"}), 400
    
    if round_num != fl_state["current_round"]:
        return jsonify({
            "error": f"Round mismatch. Server at round {fl_state['current_round']}, client at {round_num}"
        }), 400
    
    # Terima file weights
    if 'weights' not in request.files:
        return jsonify({"error": "No weights file"}), 400
    
    weights_file = request.files['weights']
    weights_data = weights_file.read()
    
    # Decompress jika compressed
    if is_compressed:
        logger.info(f"Decompressing weights from '{client_id}' ({len(weights_data)/1024/1024:.2f} MB compressed)")
        weights_data = gzip.decompress(weights_data)
        logger.info(f"Decompressed size: {len(weights_data)/1024/1024:.2f} MB")
    
    weights_buffer = io.BytesIO(weights_data)
    weights = torch.load(weights_buffer, map_location='cpu')
    
    # Simpan weights dari client
    fl_state["received_weights"][client_id] = weights
    fl_state["client_data_sizes"][client_id] = data_size
    
    num_received = len(fl_state["received_weights"])
    logger.info(f"Received weights from '{client_id}' (round {round_num}, {data_size} samples)")
    logger.info(f"Weights received: {num_received}/{fl_state['expected_clients']}")
    
    # AUTO AGGREGATION: Cek apakah sudah cukup client
    aggregation_result = None
    if fl_state["auto_aggregate"] and num_received >= fl_state["expected_clients"]:
        logger.info(f"Auto-aggregation triggered! ({num_received} clients ready)")
        aggregation_result = do_aggregation()
    
    response_data = {
        "status": "received",
        "client_id": client_id,
        "round": round_num,
        "total_received": num_received,
        "expected_clients": fl_state["expected_clients"]
    }
    
    if aggregation_result:
        response_data["aggregation"] = aggregation_result
        response_data["new_round"] = fl_state["current_round"]
    
    return jsonify(response_data)


def do_aggregation():
    """
    Internal function untuk melakukan aggregation
    Returns: dict dengan hasil aggregation atau None jika gagal
    """
    if fl_state["is_aggregating"]:
        return {"error": "Aggregation already in progress"}
    
    num_received = len(fl_state["received_weights"])
    if num_received < fl_state["min_clients_for_aggregation"]:
        return {"error": f"Not enough clients. Need {fl_state['min_clients_for_aggregation']}, got {num_received}"}
    
    fl_state["is_aggregating"] = True
    
    try:
        # Ambil weights dan data sizes
        weights_list = list(fl_state["received_weights"].values())
        data_sizes = [fl_state["client_data_sizes"][cid] for cid in fl_state["received_weights"].keys()]
        client_ids = list(fl_state["received_weights"].keys())
        
        logger.info("="*60)
        logger.info(f"FEDERATED AVERAGING - Round {fl_state['current_round']}")
        logger.info("="*60)
        logger.info(f"Clients participating: {client_ids}")
        logger.info(f"Data sizes: {data_sizes}")
        logger.info(f"Total data: {sum(data_sizes)} samples")
        
        # Hitung contribution percentage
        total_data = sum(data_sizes)
        for cid, size in zip(client_ids, data_sizes):
            pct = (size / total_data) * 100
            logger.info(f"{cid}: {size} samples ({pct:.1f}% contribution)")
        
        # FedAvg
        logger.info("Performing FedAvg aggregation...")
        aggregated_weights = fedavg(weights_list, data_sizes)
        
        # Simpan model baru
        save_global_model(aggregated_weights)
        
        # Evaluasi model pada test data
        eval_result = evaluate_model(aggregated_weights, N_CLASSES)
        
        if eval_result:
            bacc = eval_result["balanced_accuracy"]
            acc = eval_result["accuracy"]
            
            logger.info(f"📊 Evaluation Results:")
            logger.info(f"   Accuracy: {acc*100:.2f}%")
            logger.info(f"   Balanced Accuracy: {bacc*100:.2f}%")
            
            # Print confusion matrix
            logger.info(f"   Confusion Matrix:")
            for row in eval_result["confusion_matrix"]:
                logger.info(f"   {row}")
            
            # Check if this is the best model
            if bacc > fl_state["best_bacc"]:
                fl_state["best_bacc"] = bacc
                fl_state["best_round"] = fl_state["current_round"]
                save_best_model(aggregated_weights, fl_state["current_round"], bacc)
            else:
                logger.info(f"   (Best BACC: {fl_state['best_bacc']*100:.2f}% at round {fl_state['best_round']})")
            
            # Save to history
            fl_state["evaluation_history"].append({
                "round": fl_state["current_round"],
                "accuracy": acc,
                "balanced_accuracy": bacc,
                "timestamp": datetime.now().isoformat()
            })
        
        # Update state
        old_round = fl_state["current_round"]
        fl_state["current_round"] += 1
        fl_state["received_weights"] = {}
        fl_state["client_data_sizes"] = {}
        fl_state["first_upload_time"] = None  # Reset untuk round berikutnya
        
        logger.info("✅ AGGREGATION COMPLETE!")
        logger.info(f"Round: {old_round} -> {fl_state['current_round']}")
        logger.info("New global model saved!")
        logger.info("="*60)
        
        result = {
            "status": "aggregated",
            "previous_round": old_round,
            "new_round": fl_state["current_round"],
            "clients_aggregated": len(weights_list),
            "client_ids": client_ids,
            "total_samples": sum(data_sizes)
        }
        
        if eval_result:
            result["evaluation"] = {
                "accuracy": eval_result["accuracy"],
                "balanced_accuracy": eval_result["balanced_accuracy"]
            }
            result["best_bacc"] = fl_state["best_bacc"]
            result["best_round"] = fl_state["best_round"]
        
        return result
        
    except Exception as e:
        logger.error(f"Aggregation failed: {e}")
        return {"error": str(e)}
        
    finally:
        fl_state["is_aggregating"] = False


@app.route('/aggregate', methods=['POST'])
def trigger_aggregation():
    """
    Trigger FedAvg aggregation (manual)
    Bisa dipanggil manual jika auto_aggregate=False
    """
    result = do_aggregation()
    
    if "error" in result:
        return jsonify(result), 400
    
    return jsonify(result)


@app.route('/config', methods=['GET', 'POST'])
def configure():
    """
    Get atau update konfigurasi FL server
    """
    if request.method == 'GET':
        return jsonify({
            "auto_aggregate": fl_state["auto_aggregate"],
            "use_time_based": fl_state["use_time_based"],
            "use_count_based": fl_state["use_count_based"],
            "aggregation_wait_time": fl_state["aggregation_wait_time"],
            "expected_clients": fl_state["expected_clients"],
            "min_clients_for_aggregation": fl_state["min_clients_for_aggregation"]
        })
    
    # POST - Update config
    data = request.json
    
    if "auto_aggregate" in data:
        fl_state["auto_aggregate"] = bool(data["auto_aggregate"])
    
    if "use_time_based" in data:
        fl_state["use_time_based"] = bool(data["use_time_based"])
    
    if "use_count_based" in data:
        fl_state["use_count_based"] = bool(data["use_count_based"])
    
    if "aggregation_wait_time" in data:
        fl_state["aggregation_wait_time"] = int(data["aggregation_wait_time"])
    
    if "expected_clients" in data:
        val = data["expected_clients"]
        fl_state["expected_clients"] = int(val) if val else None
    
    if "min_clients_for_aggregation" in data:
        fl_state["min_clients_for_aggregation"] = int(data["min_clients_for_aggregation"])
    
    logger.info(f"Config updated: {data}")
    
    return jsonify({
        "status": "updated",
        "auto_aggregate": fl_state["auto_aggregate"],
        "use_time_based": fl_state["use_time_based"],
        "use_count_based": fl_state["use_count_based"],
        "aggregation_wait_time": fl_state["aggregation_wait_time"],
        "expected_clients": fl_state["expected_clients"],
        "min_clients_for_aggregation": fl_state["min_clients_for_aggregation"]
    })


@app.route('/status', methods=['GET'])
def get_status():
    """Get FL server status"""
    return jsonify({
        "current_round": fl_state["current_round"],
        "registered_clients": list(fl_state["registered_clients"].keys()),
        "weights_received": list(fl_state["received_weights"].keys()),
        "weights_received_count": len(fl_state["received_weights"]),
        "use_time_based": fl_state["use_time_based"],
        "use_count_based": fl_state["use_count_based"],
        "aggregation_wait_time": fl_state["aggregation_wait_time"],
        "expected_clients": fl_state["expected_clients"],
        "min_clients_for_aggregation": fl_state["min_clients_for_aggregation"],
        "auto_aggregate": fl_state["auto_aggregate"],
        "is_aggregating": fl_state["is_aggregating"],
        "first_upload_time": fl_state["first_upload_time"].isoformat() if fl_state["first_upload_time"] else None,
        "best_bacc": fl_state["best_bacc"],
        "best_round": fl_state["best_round"]
    })


@app.route('/evaluation/history', methods=['GET'])
def get_evaluation_history():
    """Get evaluation history semua round"""
    return jsonify({
        "current_round": fl_state["current_round"],
        "best_bacc": fl_state["best_bacc"],
        "best_round": fl_state["best_round"],
        "history": fl_state["evaluation_history"]
    })


@app.route('/model/best', methods=['GET'])
def download_best_model():
    """Download best model"""
    if not os.path.exists(BEST_MODEL_PATH):
        return jsonify({"error": "No best model available yet"}), 404
    
    return send_file(
        BEST_MODEL_PATH,
        mimetype='application/octet-stream',
        as_attachment=True,
        download_name=f'best_model_round_{fl_state["best_round"]}.pth'
    )


@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint untuk inference menggunakan model global
    Request: {"image_base64": "..."} atau file upload
    """
    # TODO: Implement inference logic
    return jsonify({"error": "Not implemented yet"}), 501


# ======================= CHUNKED UPLOAD ENDPOINTS =======================

@app.route('/model/upload_chunk', methods=['POST'])
def upload_chunk():
    """
    Menerima chunk dari weights upload
    Request JSON: {client_id, upload_id, chunk_idx, total_chunks, chunk_data, data_size, round}
    """
    data = request.json
    
    client_id = data.get("client_id")
    upload_id = data.get("upload_id")
    chunk_idx = data.get("chunk_idx")
    total_chunks = data.get("total_chunks")
    chunk_data = data.get("chunk_data")
    round_num = data.get("round", 0)
    
    if not all([client_id, upload_id, chunk_data is not None]):
        return jsonify({"error": "Missing required fields"}), 400
    
    if round_num != fl_state["current_round"]:
        return jsonify({
            "error": f"Round mismatch. Server at round {fl_state['current_round']}, client at {round_num}"
        }), 400
    
    # Initialize storage untuk upload ini jika belum ada
    if upload_id not in chunked_uploads:
        chunked_uploads[upload_id] = {
            "client_id": client_id,
            "total_chunks": total_chunks,
            "chunks": {},
            "data_size": data.get("data_size", 0),
            "round": round_num,
            "created_at": datetime.now().isoformat()
        }
    
    # Simpan chunk
    chunked_uploads[upload_id]["chunks"][chunk_idx] = chunk_data
    
    received_chunks = len(chunked_uploads[upload_id]["chunks"])
    logger.info(f"Received chunk {chunk_idx+1}/{total_chunks} from '{client_id}' (upload: {upload_id})")
    
    return jsonify({
        "status": "chunk_received",
        "upload_id": upload_id,
        "chunk_idx": chunk_idx,
        "received_chunks": received_chunks,
        "total_chunks": total_chunks
    })


@app.route('/model/upload_complete', methods=['POST'])
def upload_complete():
    """
    Finalize chunked upload - reassemble chunks dan proses weights
    Request JSON: {client_id, upload_id, data_size, round}
    """
    import gzip
    import base64
    
    data = request.json
    
    client_id = data.get("client_id")
    upload_id = data.get("upload_id")
    data_size = data.get("data_size", 0)
    round_num = data.get("round", 0)
    
    if not upload_id or upload_id not in chunked_uploads:
        return jsonify({"error": "Upload not found"}), 404
    
    upload_data = chunked_uploads[upload_id]
    
    # Verify all chunks received
    total_chunks = upload_data["total_chunks"]
    received_chunks = len(upload_data["chunks"])
    
    if received_chunks != total_chunks:
        return jsonify({
            "error": f"Incomplete upload. Expected {total_chunks} chunks, got {received_chunks}"
        }), 400
    
    logger.info(f"Reassembling {total_chunks} chunks from '{client_id}'...")
    
    try:
        # Reassemble chunks in order
        encoded_data = ""
        for i in range(total_chunks):
            encoded_data += upload_data["chunks"][i]
        
        # Decode base64
        compressed_data = base64.b64decode(encoded_data)
        logger.info(f"Compressed size: {len(compressed_data)/1024/1024:.2f} MB")
        
        # Decompress
        weights_data = gzip.decompress(compressed_data)
        logger.info(f"Decompressed size: {len(weights_data)/1024/1024:.2f} MB")
        
        # Load weights
        weights_buffer = io.BytesIO(weights_data)
        weights = torch.load(weights_buffer, map_location='cpu')
        
        # Cleanup chunked upload data
        del chunked_uploads[upload_id]
        
        # Simpan weights dari client
        fl_state["received_weights"][client_id] = weights
        fl_state["client_data_sizes"][client_id] = data_size
        
        num_received = len(fl_state["received_weights"])
        logger.info(f"✅ Weights assembled from '{client_id}' (round {round_num}, {data_size} samples)")
        logger.info(f"Weights received: {num_received} clients")
        
        # AUTO AGGREGATION - cek kedua kondisi
        aggregation_result = None
        
        if fl_state["auto_aggregate"]:
            # 1. Count-based: agregasi jika jumlah client tercapai
            if fl_state["use_count_based"] and fl_state["expected_clients"]:
                if num_received >= fl_state["expected_clients"]:
                    logger.info(f"📊 Count-based aggregation triggered! ({num_received}/{fl_state['expected_clients']} clients)")
                    aggregation_result = do_aggregation()
                else:
                    # Belum cukup client - TIDAK agregasi
                    logger.info(f"⏳ Waiting for more clients... ({num_received}/{fl_state['expected_clients']})")
            
            # 2. Time-based: schedule timer (HANYA jika time_based aktif DAN belum agregasi dari count)
            elif fl_state["use_time_based"] and aggregation_result is None:
                if fl_state["first_upload_time"] is None:
                    fl_state["first_upload_time"] = datetime.now()
                    schedule_aggregation()
                    logger.info(f"⏱️ Timer started. Aggregation in {fl_state['aggregation_wait_time']}s (or when more clients join)")
                else:
                    # Reset timer setiap ada upload baru
                    schedule_aggregation()
            
            # 3. Jika TIDAK count_based dan TIDAK time_based, dan hanya 1 client expected
            elif not fl_state["use_count_based"] and not fl_state["use_time_based"]:
                # Mode manual - tidak auto agregasi
                logger.info(f"📝 Manual mode: {num_received} clients uploaded. Call /aggregate to trigger.")
        
        response_data = {
            "status": "received",
            "client_id": client_id,
            "round": round_num,
            "total_received": num_received,
            "use_time_based": fl_state["use_time_based"],
            "use_count_based": fl_state["use_count_based"],
        }
        
        if fl_state["use_time_based"]:
            response_data["aggregation_wait_time"] = fl_state["aggregation_wait_time"]
        if fl_state["use_count_based"] and fl_state["expected_clients"]:
            response_data["expected_clients"] = fl_state["expected_clients"]
        
        if aggregation_result:
            response_data["aggregation"] = aggregation_result
            response_data["new_round"] = fl_state["current_round"]
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error reassembling weights: {e}")
        import traceback
        traceback.print_exc()
        # Cleanup on error
        if upload_id in chunked_uploads:
            del chunked_uploads[upload_id]
        return jsonify({"error": str(e)}), 500


# ======================= MAIN =======================
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='FL Server dengan aggregation fleksibel')
    parser.add_argument('--time_based', action='store_true', default=True,
                        help='Aktifkan time-based aggregation (default: aktif)')
    parser.add_argument('--no_time_based', action='store_true',
                        help='Nonaktifkan time-based aggregation')
    parser.add_argument('--count_based', action='store_true',
                        help='Aktifkan count-based aggregation')
    parser.add_argument('--wait_time', type=int, default=30, 
                        help='Detik menunggu sebelum aggregation (time_based)')
    parser.add_argument('--expected_clients', type=int, default=None, 
                        help='Jumlah client yang diharapkan (count_based)')
    parser.add_argument('--port', type=int, default=5000, help='Server port')
    parser.add_argument('--n_classes', type=int, default=2, 
                        help='Jumlah kelas (default: 2 for Binary Classification)')
    parser.add_argument('--test_data', type=str, 
                        default='D:/FL Tester/Dataset/ISIC_2019_Test_Binary', 
                        help='Path ke folder test data (harus ada labels.csv dan images/)')
    args = parser.parse_args()
    
    # Set config dari arguments
    fl_state["use_time_based"] = not args.no_time_based
    fl_state["use_count_based"] = args.count_based
    fl_state["aggregation_wait_time"] = args.wait_time
    fl_state["expected_clients"] = args.expected_clients
    
    # Set global variables
    N_CLASSES = args.n_classes
    TEST_DATA_DIR = args.test_data
    
    if args.expected_clients:
        fl_state["min_clients_for_aggregation"] = args.expected_clients
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    if not os.path.exists(GLOBAL_MODEL_PATH):
        logger.warning("No global model found. Run: python init_model.py")
    
    # Check test data
    test_csv_path = os.path.join(TEST_DATA_DIR, 'labels.csv')
    test_images_path = os.path.join(TEST_DATA_DIR, 'images')
    test_data_available = os.path.exists(test_csv_path) and os.path.exists(test_images_path)
    
    logger.info("="*50)
    logger.info("FL SERVER STARTED")
    logger.info("="*50)
    logger.info(f"⚙️  AGGREGATION SETTINGS:")
    logger.info(f"   Time-based: {fl_state['use_time_based']} (wait: {fl_state['aggregation_wait_time']}s)")
    logger.info(f"   Count-based: {fl_state['use_count_based']} (expected: {fl_state['expected_clients']})")
    if fl_state['use_count_based'] and not fl_state['use_time_based']:
        logger.info(f"   ✅ SYNCHRONOUS MODE: Aggregation ONLY when {fl_state['expected_clients']} clients upload")
    elif fl_state['use_time_based'] and not fl_state['use_count_based']:
        logger.info(f"   ⏱️  TIME-BASED MODE: Aggregation after {fl_state['aggregation_wait_time']}s timeout")
    elif fl_state['use_time_based'] and fl_state['use_count_based']:
        logger.info(f"   🔄 HYBRID MODE: Whichever comes first")
    else:
        logger.info(f"   📝 MANUAL MODE: Call /aggregate endpoint to trigger")
    logger.info(f"📊 N_Classes: {N_CLASSES}")
    logger.info(f"📁 Test data: {TEST_DATA_DIR} ({'✅ Available' if test_data_available else '❌ Not found'})")
    logger.info(f"💾 Model: {MODEL_DIR}")
    logger.info(f"📝 Log: {os.path.join(LOG_DIR, 'server.log')}")
    logger.info("="*50)
    
    app.run(host='0.0.0.0', port=args.port, debug=True, threaded=True)
