"""
FL Client - Melakukan local training dan komunikasi dengan server
"""
import os
import io
import sys
import copy
import argparse
import requests
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from torchvision import transforms
from datetime import datetime
import numpy as np

# Import dari folder lokal (tidak perlu FedIIC)
from networks.networks import efficientb0


def setup_logger(client_id, log_dir="logs"):
    """Setup logging untuk client"""
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f"client_{client_id}.log")
    
    logger = logging.getLogger(f'FL_Client_{client_id}')
    logger.setLevel(logging.INFO)
    
    # File handler
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Format
    formatter = logging.Formatter('[%(asctime)s] [CLIENT %(name)s] %(message)s', 
                                  datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger, log_file

class FLClient:
    def __init__(self, client_id, server_url, data_dir, n_classes=2, log_dir="logs",
                 batch_size=32, lr=3e-4, local_epochs=1, weight_decay=5e-4,
                 optimizer_type='adam', lr_scheduler=None, seed=42):
        self.client_id = client_id
        self.server_url = server_url
        self.data_dir = data_dir  # Default: ./data untuk Colab
        self.n_classes = n_classes  # Default: 2 (Binary: Normal vs Abnormal)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # ============================================
        # REPRODUCIBILITY SEED
        # Same as Centralized Training for fair comparison
        # ============================================
        self.seed = seed
        self._set_seed(seed)
        
        # Setup logging
        self.logger, self.log_file = setup_logger(client_id, log_dir)
        
        # Model
        self.model = None
        self.current_round = 0
        
        # ============================================
        # TRAINING CONFIG - FINE TUNING PARAMETERS
        # ============================================
        self.batch_size = batch_size          # Ukuran batch (default: 32)
        self.lr = lr                          # Learning rate (default: 3e-4)
        self.local_epochs = local_epochs      # Epoch per round (default: 1)
        self.weight_decay = weight_decay      # Weight decay/L2 regularization (default: 5e-4)
        self.optimizer_type = optimizer_type  # 'adam', 'sgd', 'adamw'
        self.lr_scheduler = lr_scheduler      # 'step', 'cosine', None
        
        # Adam specific
        self.adam_betas = (0.9, 0.999)        # Beta parameters untuk Adam
        
        # SGD specific  
        self.sgd_momentum = 0.9               # Momentum untuk SGD
        
        # Learning rate scheduler
        self.lr_step_size = 10                # Step size untuk StepLR
        self.lr_gamma = 0.1                   # Gamma untuk StepLR
        
        # Data augmentation (bisa diaktifkan untuk training lebih robust)
        self.use_augmentation = True
        
        # ============================================
        # TRAIN/VAL SPLIT CONFIG (untuk fair comparison)
        # Same as Centralized Training: 85% train, 15% val
        # NOTE: Test dilakukan di SERVER setelah aggregation!
        # ============================================
        self.train_val_split = True           # Enable train/val split
        self.train_ratio = 0.85               # 85% untuk training
        self.val_ratio = 0.15                 # 15% untuk validation
        self.split_seed = seed                # Seed untuk reproducible split (sama dengan global seed)
        
        # Class names untuk binary classification
        self.class_names = ['Normal', 'Abnormal'] if n_classes == 2 else [f'Class_{i}' for i in range(n_classes)]
        
        self.logger.info(f"Initialized")
        self.logger.info(f"Server: {self.server_url}")
        self.logger.info(f"Data directory: {self.data_dir}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Log file: {self.log_file}")
        self.logger.info(f"Classes: {self.n_classes} ({self.class_names})")
        self.logger.info(f"--- Reproducibility ---")
        self.logger.info(f"Seed: {self.seed}")
        self.logger.info(f"--- Training Config ---")
        self.logger.info(f"Batch size: {self.batch_size}")
        self.logger.info(f"Learning rate: {self.lr}")
        self.logger.info(f"Local epochs: {self.local_epochs}")
        self.logger.info(f"Weight decay: {self.weight_decay}")
        self.logger.info(f"Optimizer: {self.optimizer_type}")
        self.logger.info(f"LR Scheduler: {self.lr_scheduler}")
        self.logger.info(f"--- Data Split Config (Fair Comparison) ---")
        self.logger.info(f"Train/Val Split: {self.train_val_split}")
        self.logger.info(f"Train ratio: {self.train_ratio*100:.0f}%")
        self.logger.info(f"Val ratio: {self.val_ratio*100:.0f}%")
        self.logger.info(f"NOTE: Test evaluation dilakukan di SERVER setelah aggregation!")
    
    def _set_seed(self, seed):
        """
        Set semua random seed untuk reproducibility
        SAMA dengan Centralized Training
        """
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Untuk full determinism (mungkin sedikit lebih lambat)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    def register(self):
        """Daftar ke server"""
        data_size = self._get_data_size()
        
        response = requests.post(
            f"{self.server_url}/register",
            json={"client_id": self.client_id, "data_size": data_size}
        )
        
        if response.status_code == 200:
            result = response.json()
            self.current_round = result["current_round"]
            self.logger.info(f"Registered successfully (round {self.current_round})")
            return True
        else:
            self.logger.error(f"Registration failed: {response.text}")
            return False
    
    def download_global_model(self):
        """Download model global dari server"""
        self.logger.info("Downloading global model...")
        
        response = requests.get(
            f"{self.server_url}/model/download",
            params={"client_id": self.client_id}
        )
        
        if response.status_code == 200:
            # Load model dari response
            weights_buffer = io.BytesIO(response.content)
            state_dict = torch.load(weights_buffer, map_location=self.device)
            
            # Buat model dan load weights
            self.model = efficientb0(n_classes=self.n_classes, args=None).to(self.device)
            self.model.load_state_dict(state_dict)
            
            self.logger.info("Global model downloaded successfully")
            return True
        else:
            self.logger.error(f"Download failed: {response.text}")
            return False
    
    def upload_weights(self):
        """Upload weights ke server menggunakan chunked upload untuk menghindari 413 error"""
        self.logger.info("Uploading weights (chunked)...")
        
        import gzip
        import base64
        import hashlib
        
        # Simpan round saat mulai upload untuk tracking
        upload_round = self.current_round
        
        # Simpan weights ke buffer lalu kompres dengan gzip
        weights_buffer = io.BytesIO()
        torch.save(self.model.state_dict(), weights_buffer)
        weights_data = weights_buffer.getvalue()
        original_size = len(weights_data)
        
        # Kompres untuk mengurangi ukuran
        compressed_data = gzip.compress(weights_data, compresslevel=9)
        compressed_size = len(compressed_data)
        
        self.logger.info(f"Weights size: {original_size/1024/1024:.2f} MB -> {compressed_size/1024/1024:.2f} MB (compressed)")
        
        # Encode ke base64 untuk transfer aman
        encoded_data = base64.b64encode(compressed_data).decode('utf-8')
        total_size = len(encoded_data)
        
        # Chunk size 500KB (aman untuk kebanyakan server)
        CHUNK_SIZE = 500 * 1024
        total_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
        
        # Generate upload ID untuk tracking
        upload_id = hashlib.md5(f"{self.client_id}_{upload_round}_{datetime.now().isoformat()}".encode()).hexdigest()[:16]
        
        self.logger.info(f"Uploading in {total_chunks} chunks for round {upload_round} (upload_id: {upload_id})")
        
        data_size = self._get_data_size()
        
        # Upload setiap chunk
        for chunk_idx in range(total_chunks):
            start = chunk_idx * CHUNK_SIZE
            end = min(start + CHUNK_SIZE, total_size)
            chunk_data = encoded_data[start:end]
            
            try:
                response = requests.post(
                    f"{self.server_url}/model/upload_chunk",
                    json={
                        "client_id": self.client_id,
                        "upload_id": upload_id,
                        "chunk_idx": chunk_idx,
                        "total_chunks": total_chunks,
                        "chunk_data": chunk_data,
                        "data_size": data_size,
                        "round": upload_round
                    },
                    timeout=60
                )
                
                if response.status_code != 200:
                    error_msg = response.text
                    self.logger.error(f"Chunk {chunk_idx+1}/{total_chunks} upload failed: {error_msg}")
                    
                    # Cek apakah round mismatch - jika ya, sync round
                    if "Round mismatch" in error_msg:
                        self.logger.warning("⚠️ Round mismatch detected during upload!")
                        self._sync_round_with_server()
                    
                    return False, False
                
                # Log progress setiap 10 chunks untuk mengurangi spam
                if chunk_idx % 10 == 0 or chunk_idx == total_chunks - 1:
                    self.logger.info(f"Chunk {chunk_idx+1}/{total_chunks} uploaded")
                
            except Exception as e:
                self.logger.error(f"Chunk upload error: {e}")
                return False, False
        
        # Finalize upload
        try:
            response = requests.post(
                f"{self.server_url}/model/upload_complete",
                json={
                    "client_id": self.client_id,
                    "upload_id": upload_id,
                    "data_size": data_size,
                    "round": upload_round
                },
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json()
                total_received = result.get('total_received', 0)
                self.logger.info(f"Weights uploaded ({total_received} clients this round)")
                
                # Cek apakah aggregation sudah terjadi
                if "aggregation" in result:
                    self.logger.info("✅ Aggregation completed!")
                    self.logger.info(f"New round: {result['new_round']}")
                    self.current_round = result['new_round']
                    return True, True  # (success, aggregation_done)
                
                return True, False  # (success, aggregation_not_done_yet)
            else:
                self.logger.error(f"Upload finalize failed: {response.text}")
                return False, False
                
        except Exception as e:
            self.logger.error(f"Upload finalize error: {e}")
            return False, False
    
    def wait_for_aggregation(self, timeout=None, poll_interval=5):
        """
        Tunggu sampai aggregation selesai (jika belum)
        
        Parameters:
        -----------
        timeout : int or None
            Maksimum waktu tunggu (detik). None = tunggu tanpa batas (untuk count-based)
        poll_interval : int
            Interval polling (detik)
        """
        import time
        
        start_time = time.time()
        initial_round = self.current_round
        
        self.logger.info(f"Waiting for aggregation (round {initial_round})...")
        self.logger.info(f"Timeout: {'No limit (waiting for all clients)' if timeout is None else f'{timeout}s'}")
        
        while True:
            # Check timeout hanya jika timeout di-set
            if timeout is not None and (time.time() - start_time) > timeout:
                self.logger.warning("Timeout waiting for aggregation")
                return False
            
            try:
                response = requests.get(f"{self.server_url}/status")
                if response.status_code == 200:
                    status = response.json()
                    server_round = status["current_round"]
                    
                    # Jika round sudah naik, berarti aggregation selesai
                    if server_round > initial_round:
                        self.logger.info(f"✅ Aggregation completed! Round: {initial_round} -> {server_round}")
                        self.current_round = server_round
                        return True
                    
                    # Tampilkan progress
                    received = status["weights_received_count"]
                    expected = status.get("expected_clients", "?")
                    use_count_based = status.get("use_count_based", False)
                    use_time_based = status.get("use_time_based", True)
                    
                    if use_count_based and expected:
                        self.logger.info(f"Waiting for all clients... ({received}/{expected} uploaded)")
                    elif use_time_based:
                        wait_time = status.get("aggregation_wait_time", 30)
                        self.logger.info(f"Waiting... ({received} clients uploaded)")
                    else:
                        self.logger.info(f"Waiting... ({received} clients uploaded)")
                    
            except Exception as e:
                self.logger.error(f"Error checking status: {e}")
            
            time.sleep(poll_interval)
    
    def local_train(self, prototypes=None, loss_class=None):
        """
        Melakukan local training pada data lokal
        """
        self.logger.info("Starting local training...")
        
        if self.model is None:
            self.logger.error("No model loaded")
            return False
        
        # Load local dataset
        train_loader = self._get_dataloader(mode='train')
        if train_loader is None:
            return False
        
        self.model.train()
        
        # ============================================
        # OPTIMIZER SELECTION
        # ============================================
        if self.optimizer_type.lower() == 'adam':
            optimizer = torch.optim.Adam(
                self.model.parameters(), 
                lr=self.lr, 
                betas=self.adam_betas, 
                weight_decay=self.weight_decay
            )
        elif self.optimizer_type.lower() == 'adamw':
            optimizer = torch.optim.AdamW(
                self.model.parameters(), 
                lr=self.lr, 
                betas=self.adam_betas, 
                weight_decay=self.weight_decay
            )
        elif self.optimizer_type.lower() == 'sgd':
            optimizer = torch.optim.SGD(
                self.model.parameters(), 
                lr=self.lr, 
                momentum=self.sgd_momentum,
                weight_decay=self.weight_decay
            )
        else:
            self.logger.warning(f"Unknown optimizer '{self.optimizer_type}', using Adam")
            optimizer = torch.optim.Adam(
                self.model.parameters(), 
                lr=self.lr, 
                weight_decay=self.weight_decay
            )
        
        # ============================================
        # LEARNING RATE SCHEDULER (OPTIONAL)
        # ============================================
        scheduler = None
        if self.lr_scheduler == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, 
                step_size=self.lr_step_size, 
                gamma=self.lr_gamma
            )
        elif self.lr_scheduler == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                T_max=self.local_epochs
            )
        
        # Loss functions
        ce_criterion = nn.CrossEntropyLoss()
        
        # Training loop
        for epoch in range(self.local_epochs):
            epoch_loss = 0
            num_batches = 0
            correct = 0
            total = 0
            
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Forward pass
                _, logits = self.model(images)
                
                # Loss (simplified - hanya CE untuk deployment)
                loss = ce_criterion(logits, labels)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                
                # Hitung accuracy
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                if batch_idx % 10 == 0:
                    self.logger.info(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")
            
            # Update learning rate
            if scheduler is not None:
                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]
                self.logger.info(f"Learning rate: {current_lr:.6f}")
            
            avg_loss = epoch_loss / num_batches
            accuracy = 100 * correct / total
            self.logger.info(f"Epoch {epoch+1} completed. Avg Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
        
        self.logger.info("Local training completed")
        return True
    
    def _get_dataloader(self, mode='train'):
        """
        Load local dataset dengan train/val split untuk fair comparison
        
        Parameters:
        -----------
        mode : str
            'train' - Training data (85% dari client data)
            'val' - Validation data (15% dari client data)
            
        NOTE: Test evaluation dilakukan di SERVER setelah aggregation!
        """
        from dataset_loader import LocalDataset
        
        try:
            # ============================================
            # DATA AUGMENTATION CONFIG
            # ============================================
            if mode == 'train' and self.use_augmentation:
                # Training dengan augmentation
                transform = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.RandomCrop(224),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomRotation(20),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
            else:
                # Validation tanpa augmentation
                transform = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
            
            # ============================================
            # LOAD DATASET BERDASARKAN MODE
            # ============================================
            if mode == 'val':
                # Validation set (15% dari client data)
                dataset = LocalDataset(self.data_dir, transform=transform, mode='val', seed=self.split_seed)
                shuffle = False
                
            else:  # mode == 'train'
                # Training set (85% dari client data)
                if self.train_val_split:
                    dataset = LocalDataset(self.data_dir, transform=transform, mode='train', seed=self.split_seed)
                else:
                    # Jika split dimatikan, gunakan semua data (tidak recommended)
                    dataset = LocalDataset(self.data_dir, transform=transform, mode='all')
                shuffle = True
            
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=0)
            
            self.logger.info(f"DataLoader created: {len(dataset)} samples (mode={mode})")
            
            # Log class distribution
            dist = dataset.get_class_distribution()
            self.logger.info(f"Class distribution: {dict(dist)}")
            
            return loader
            
        except Exception as e:
            self.logger.error(f"Error loading dataset: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _get_data_size(self):
        """Get jumlah data lokal"""
        try:
            # Count images in data directory
            count = 0
            for root, dirs, files in os.walk(self.data_dir):
                for f in files:
                    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                        count += 1
            return count
        except:
            return 0
    
    def _sync_round_with_server(self):
        """
        Sync current_round dengan server.
        Returns: (success, round_changed)
        """
        try:
            response = requests.get(f"{self.server_url}/status", timeout=30)
            if response.status_code == 200:
                status = response.json()
                server_round = status["current_round"]
                if server_round != self.current_round:
                    old_round = self.current_round
                    self.current_round = server_round
                    self.logger.info(f"🔄 Round synced: {old_round} -> {server_round}")
                    return True, True  # success, round_changed
                return True, False  # success, no change
        except Exception as e:
            self.logger.warning(f"Could not sync round: {e}")
        return False, False
    
    def run_one_round(self):
        """Jalankan satu round FL dengan proper synchronization"""
        
        # 1. SYNC ROUND sebelum mulai apapun
        self._sync_round_with_server()
        
        self.logger.info("="*50)
        self.logger.info(f"Starting Round {self.current_round}")
        self.logger.info("="*50)
        
        # Simpan round saat ini untuk validasi
        round_at_start = self.current_round
        
        # 2. Download global model
        if not self.download_global_model():
            return False
        
        # 3. Local training
        if not self.local_train():
            return False
        
        # 4. SYNC ROUND lagi sebelum upload (cek apakah round berubah selama training)
        sync_success, round_changed = self._sync_round_with_server()
        
        if round_changed:
            # Round berubah selama training - skip upload, langsung ke round baru
            self.logger.warning(f"⚠️ Round changed during training! Skipping upload.")
            self.logger.info(f"Will start fresh at round {self.current_round}")
            return True  # Return True agar tidak retry, tapi langsung ke round baru
        
        # 5. Upload weights
        success, aggregation_done = self.upload_weights()
        if not success:
            # Upload gagal - sync round dan cek apakah round sudah naik
            self._sync_round_with_server()
            if self.current_round > round_at_start:
                # Round sudah naik, berarti client lain sudah selesai
                self.logger.info(f"Round already advanced to {self.current_round}. Moving on.")
                return True  # Dianggap sukses, lanjut ke round baru
            return False  # Benar-benar gagal
        
        # 6. Tunggu aggregation jika belum selesai (tanpa timeout - tunggu semua client)
        if not aggregation_done:
            # timeout=None berarti tunggu tanpa batas sampai semua client upload
            if not self.wait_for_aggregation(timeout=None):
                return False
        
        self.logger.info(f"✅ Round completed! Next round: {self.current_round}")
        return True
    
    def run_continuous(self, max_rounds=200):
        """
        Jalankan FL secara continuous sampai max_rounds
        NOTE: Evaluasi pada test set dilakukan di SERVER setelah aggregation!
        """
        self.logger.info("="*50)
        self.logger.info("Starting continuous FL training")
        self.logger.info(f"Max rounds: {max_rounds}")
        self.logger.info(f"Train/Val Split: {self.train_val_split} (85%/15%)")
        self.logger.info("NOTE: Test evaluation dilakukan di SERVER!")
        self.logger.info("="*50)
        
        rounds_completed = 0
        
        while rounds_completed < max_rounds:
            success = self.run_one_round()
            
            if not success:
                self.logger.warning("Round failed. Retrying in 10 seconds...")
                import time
                time.sleep(10)
                continue
            
            rounds_completed += 1
            self.logger.info(f"Progress: {rounds_completed}/{max_rounds} rounds completed")
        
        # Download dan simpan model final setelah semua round selesai
        self.logger.info("="*50)
        self.logger.info("Downloading final global model...")
        if self.download_global_model():
            self.save_final_model()
            
            # Validasi pada validation set lokal (bukan test set)
            self.logger.info("")
            self.logger.info("*** VALIDATING ON LOCAL VALIDATION SET ***")
            self.logger.info("*** (Test evaluation is done on SERVER after aggregation) ***")
            self.validate_on_local_data()
        
        self.logger.info("="*50)
        self.logger.info(f"🎉 Training completed! Total rounds: {rounds_completed}")
        self.logger.info("="*50)
    
    def save_final_model(self):
        """Simpan model final ke disk"""
        if self.model is None:
            self.logger.error("No model to save")
            return False
        
        os.makedirs("models", exist_ok=True)
        
        # Simpan model
        model_path = f"models/final_model_{self.client_id}.pth"
        torch.save(self.model.state_dict(), model_path)
        self.logger.info(f"✅ Final model saved to: {model_path}")
        
        # Simpan juga info training
        info_path = f"models/training_info_{self.client_id}.txt"
        with open(info_path, 'w') as f:
            f.write(f"Client ID: {self.client_id}\n")
            f.write(f"Final Round: {self.current_round}\n")
            f.write(f"Data Directory: {self.data_dir}\n")
            f.write(f"Data Size: {self._get_data_size()}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        self.logger.info(f"✅ Training info saved to: {info_path}")
        
        return True
    
    def validate_on_local_data(self):
        """
        Validasi model pada validation set lokal (15% client data)
        NOTE: Ini BUKAN test evaluation! Test dilakukan di SERVER.
        
        Returns: dict dengan metrics dan confusion matrix
        """
        self.logger.info("="*50)
        self.logger.info("VALIDATING ON LOCAL VALIDATION SET")
        self.logger.info("(Test evaluation is done on SERVER after aggregation)")
        self.logger.info("="*50)
        
        if self.model is None:
            self.logger.error("No model to validate")
            return None
        
        self.model.eval()
        
        # Load validation dataset (15% dari client data)
        val_loader = self._get_dataloader(mode='val')
        if val_loader is None:
            return None
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                _, logits = self.model(images)
                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Hitung metrics
        metrics = self._calculate_metrics(all_labels, all_preds, all_probs)
        
        # Buat confusion matrix
        conf_matrix = self._confusion_matrix(all_labels, all_preds)
        
        # Print results
        self._print_validation_results(metrics, conf_matrix)
        
        # Simpan hasil ke file
        self._save_validation_results(metrics, conf_matrix)
        
        return {"metrics": metrics, "confusion_matrix": conf_matrix}
    
    def _calculate_metrics(self, y_true, y_pred, y_probs):
        """Hitung evaluation metrics"""
        n_classes = self.n_classes
        
        # Accuracy
        accuracy = np.mean(y_true == y_pred)
        
        # Per-class metrics
        precision = np.zeros(n_classes)
        recall = np.zeros(n_classes)
        f1 = np.zeros(n_classes)
        support = np.zeros(n_classes)
        
        for c in range(n_classes):
            tp = np.sum((y_pred == c) & (y_true == c))
            fp = np.sum((y_pred == c) & (y_true != c))
            fn = np.sum((y_pred != c) & (y_true == c))
            
            support[c] = np.sum(y_true == c)
            
            if tp + fp > 0:
                precision[c] = tp / (tp + fp)
            if tp + fn > 0:
                recall[c] = tp / (tp + fn)
            if precision[c] + recall[c] > 0:
                f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c])
        
        # Balanced Accuracy (BACC) - rata-rata recall per class
        bacc = np.mean(recall[support > 0])
        
        # Macro averages
        macro_precision = np.mean(precision[support > 0])
        macro_recall = np.mean(recall[support > 0])
        macro_f1 = np.mean(f1[support > 0])
        
        # Weighted averages
        total_support = np.sum(support)
        weighted_precision = np.sum(precision * support) / total_support
        weighted_recall = np.sum(recall * support) / total_support
        weighted_f1 = np.sum(f1 * support) / total_support
        
        return {
            "accuracy": accuracy,
            "balanced_accuracy": bacc,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "weighted_precision": weighted_precision,
            "weighted_recall": weighted_recall,
            "weighted_f1": weighted_f1,
            "per_class_precision": precision.tolist(),
            "per_class_recall": recall.tolist(),
            "per_class_f1": f1.tolist(),
            "per_class_support": support.tolist()
        }
    
    def _confusion_matrix(self, y_true, y_pred):
        """Buat confusion matrix"""
        n_classes = self.n_classes
        conf_matrix = np.zeros((n_classes, n_classes), dtype=int)
        
        for true, pred in zip(y_true, y_pred):
            conf_matrix[true][pred] += 1
        
        return conf_matrix.tolist()
    
    def _print_validation_results(self, metrics, conf_matrix):
        """Print hasil validasi ke console dan log"""
        
        # Class names untuk Binary Classification
        class_names = self.class_names
        
        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("LOCAL VALIDATION RESULTS (NOT TEST!)")
        self.logger.info("=" * 60)
        
        # Overall metrics
        self.logger.info(f"\n📊 OVERALL METRICS:")
        self.logger.info(f"   Accuracy:          {metrics['accuracy']*100:.2f}%")
        self.logger.info(f"   Balanced Accuracy: {metrics['balanced_accuracy']*100:.2f}%")
        self.logger.info(f"   Macro F1-Score:    {metrics['macro_f1']*100:.2f}%")
        self.logger.info(f"   Weighted F1-Score: {metrics['weighted_f1']*100:.2f}%")
        
        # Per-class metrics
        self.logger.info(f"\n📈 PER-CLASS METRICS:")
        self.logger.info(f"   {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
        self.logger.info(f"   {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        
        for i in range(self.n_classes):
            name = class_names[i] if i < len(class_names) else f'Class_{i}'
            prec = metrics['per_class_precision'][i]
            rec = metrics['per_class_recall'][i]
            f1 = metrics['per_class_f1'][i]
            sup = int(metrics['per_class_support'][i])
            self.logger.info(f"   {name:<10} {prec*100:>9.2f}% {rec*100:>9.2f}% {f1*100:>9.2f}% {sup:>10}")
        
        # Confusion Matrix
        self.logger.info(f"\n📋 CONFUSION MATRIX:")
        self.logger.info(f"   (Rows: Actual, Columns: Predicted)")
        self.logger.info("")
        
        # Header
        header = "           " + "".join([f"{class_names[i]:>10}" for i in range(self.n_classes)])
        self.logger.info(header)
        
        # Matrix rows
        for i in range(self.n_classes):
            row = f"   {class_names[i]:<8}"
            for j in range(self.n_classes):
                row += f"{conf_matrix[i][j]:>10}"
            self.logger.info(row)
        
        self.logger.info("")
        self.logger.info("=" * 60)
    
    def _save_validation_results(self, metrics, conf_matrix):
        """Simpan hasil validasi ke file"""
        os.makedirs("results", exist_ok=True)
        
        # Gunakan class names dari instance
        class_names = self.class_names
        
        # Save metrics as text
        metrics_path = f"results/validation_{self.client_id}.txt"
        with open(metrics_path, 'w') as f:
            f.write(f"FL Client LOCAL VALIDATION Results\n")
            f.write(f"(NOT TEST - Test is done on SERVER)\n")
            f.write(f"{'='*60}\n")
            f.write(f"Client ID: {self.client_id}\n")
            f.write(f"Final Round: {self.current_round}\n")
            f.write(f"Classification: {'Binary (Normal vs Abnormal)' if self.n_classes == 2 else f'Multi-class ({self.n_classes} classes)'}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"\n")
            f.write(f"OVERALL METRICS (LOCAL VALIDATION SET)\n")
            f.write(f"{'-'*40}\n")
            f.write(f"Accuracy:          {metrics['accuracy']*100:.4f}%\n")
            f.write(f"Balanced Accuracy: {metrics['balanced_accuracy']*100:.4f}%\n")
            f.write(f"Macro Precision:   {metrics['macro_precision']*100:.4f}%\n")
            f.write(f"Macro Recall:      {metrics['macro_recall']*100:.4f}%\n")
            f.write(f"Macro F1-Score:    {metrics['macro_f1']*100:.4f}%\n")
            f.write(f"Weighted F1-Score: {metrics['weighted_f1']*100:.4f}%\n")
            f.write(f"\n")
            f.write(f"PER-CLASS METRICS\n")
            f.write(f"{'-'*40}\n")
            f.write(f"{'Class':<10} {'Precision':>12} {'Recall':>12} {'F1-Score':>12} {'Support':>10}\n")
            for i in range(self.n_classes):
                name = class_names[i]
                f.write(f"{name:<10} {metrics['per_class_precision'][i]*100:>11.2f}% {metrics['per_class_recall'][i]*100:>11.2f}% {metrics['per_class_f1'][i]*100:>11.2f}% {int(metrics['per_class_support'][i]):>10}\n")
            f.write(f"\n")
            f.write(f"CONFUSION MATRIX\n")
            f.write(f"{'-'*40}\n")
            f.write("           " + "".join([f"{class_names[i]:>10}" for i in range(self.n_classes)]) + "\n")
            for i in range(self.n_classes):
                row = f"{class_names[i]:<10}"
                for j in range(self.n_classes):
                    row += f"{conf_matrix[i][j]:>10}"
                f.write(row + "\n")
        
        self.logger.info(f"✅ Validation results saved to: {metrics_path}")
        
        # Save confusion matrix as CSV
        csv_path = f"results/validation_confusion_matrix_{self.client_id}.csv"
        with open(csv_path, 'w') as f:
            f.write("," + ",".join(class_names[:self.n_classes]) + "\n")
            for i in range(self.n_classes):
                f.write(class_names[i] + "," + ",".join(map(str, conf_matrix[i])) + "\n")
        
        self.logger.info(f"✅ Confusion matrix saved to: {csv_path}")
        
        # Save metrics as JSON
        import json
        json_path = f"results/validation_metrics_{self.client_id}.json"
        with open(json_path, 'w') as f:
            json.dump({
                "client_id": self.client_id,
                "round": self.current_round,
                "eval_type": "local_validation",
                "note": "Test evaluation is done on SERVER after aggregation",
                "n_classes": self.n_classes,
                "class_names": class_names,
                "timestamp": datetime.now().isoformat(),
                "metrics": metrics,
                "confusion_matrix": conf_matrix
            }, f, indent=2)
        
        self.logger.info(f"✅ Metrics JSON saved to: {json_path}")


def main():
    parser = argparse.ArgumentParser(description='FL Client with Fair Comparison Support (Binary Classification)')
    
    # Required arguments
    parser.add_argument('--client_id', type=str, required=True, help='Unique client ID')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to local data (use clients_binary folder)')
    
    # Server config
    parser.add_argument('--server_url', type=str, default='http://localhost:5000', help='FL server URL')
    
    # FL config - Default ke 2 kelas (Binary Classification)
    parser.add_argument('--n_classes', type=int, default=2, 
                        help='Number of classes (default: 2 for Binary Classification)')
    parser.add_argument('--rounds', type=int, default=200, help='Number of rounds to participate')
    parser.add_argument('--mode', type=str, default='continuous', choices=['single', 'continuous'],
                        help='single: run one round, continuous: run multiple rounds')
    
    # ============================================
    # REPRODUCIBILITY
    # ============================================
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42, same as Centralized)')
    
    # ============================================
    # FAIR COMPARISON PARAMETERS
    # Client: Train (85%) + Val (15%)
    # Server: Test (ISIC_2019_Test_Binary) - setelah aggregation
    # ============================================
    parser.add_argument('--no_train_val_split', action='store_true',
                        help='Disable train/val split (NOT recommended for fair comparison)')
    
    # ============================================
    # FINE-TUNING PARAMETERS
    # ============================================
    parser.add_argument('--batch_size', type=int, default=32, 
                        help='Batch size for training (default: 32)')
    parser.add_argument('--lr', type=float, default=3e-4, 
                        help='Learning rate (default: 0.0003)')
    parser.add_argument('--local_epochs', type=int, default=1, 
                        help='Number of local epochs per round (default: 1)')
    parser.add_argument('--weight_decay', type=float, default=5e-4, 
                        help='Weight decay / L2 regularization (default: 0.0005)')
    parser.add_argument('--optimizer', type=str, default='adam', 
                        choices=['adam', 'adamw', 'sgd'],
                        help='Optimizer type (default: adam)')
    parser.add_argument('--lr_scheduler', type=str, default=None, 
                        choices=['step', 'cosine', None],
                        help='Learning rate scheduler (default: None)')
    parser.add_argument('--no_augmentation', action='store_true',
                        help='Disable data augmentation during training')
    
    args = parser.parse_args()
    
    # Buat client dengan fine-tuning parameters
    client = FLClient(
        client_id=args.client_id,
        server_url=args.server_url,
        data_dir=args.data_dir,
        n_classes=args.n_classes,
        batch_size=args.batch_size,
        lr=args.lr,
        local_epochs=args.local_epochs,
        weight_decay=args.weight_decay,
        optimizer_type=args.optimizer,
        lr_scheduler=args.lr_scheduler,
        seed=args.seed
    )
    
    # Set augmentation
    client.use_augmentation = not args.no_augmentation
    
    # Set train/val split (default: enabled untuk fair comparison)
    client.train_val_split = not args.no_train_val_split
    
    # Register ke server
    if not client.register():
        print("Failed to register. Exiting.")
        return
    
    # Jalankan berdasarkan mode
    if args.mode == 'single':
        # Single round
        if client.run_one_round():
            # Download dan simpan model setelah round selesai
            client.logger.info("Downloading final model after single round...")
            if client.download_global_model():
                client.save_final_model()
                # Validasi pada validation set lokal
                client.validate_on_local_data()
    else:
        # Continuous training
        client.run_continuous(max_rounds=args.rounds)


if __name__ == "__main__":
    main()
 