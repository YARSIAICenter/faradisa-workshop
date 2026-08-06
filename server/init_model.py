"""
Initialize global model dari pretrained atau dari hasil training FedIIC
Diubah untuk Binary Classification (2 kelas: Normal vs Abnormal)
"""
import os
import sys
import torch

# Tambahkan path ke FedIIC
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'FedIIC'))

from networks.networks import efficientb0

MODEL_DIR = "models"
GLOBAL_MODEL_PATH = os.path.join(MODEL_DIR, "global_model.pth")

# Default: 2 kelas (Binary Classification)
DEFAULT_N_CLASSES = 2

def init_from_pretrained(n_classes=DEFAULT_N_CLASSES):
    """Initialize dari pretrained ImageNet"""
    print(f"Initializing model from pretrained ImageNet ({n_classes} classes)...")
    model = efficientb0(n_classes=n_classes, args=None)
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), GLOBAL_MODEL_PATH)
    print(f"Model saved to {GLOBAL_MODEL_PATH}")
    print(f"Classes: {n_classes} ({'Binary: Normal vs Abnormal' if n_classes == 2 else 'Multi-class'})")

def init_from_trained(trained_model_path, n_classes=DEFAULT_N_CLASSES):
    """Initialize dari model yang sudah ditraining (best_model.pth)"""
    print(f"Loading trained model from {trained_model_path}...")
    
    if not os.path.exists(trained_model_path):
        print(f"ERROR: File not found: {trained_model_path}")
        return
    
    state_dict = torch.load(trained_model_path, map_location='cpu')
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(state_dict, GLOBAL_MODEL_PATH)
    print(f"Model saved to {GLOBAL_MODEL_PATH}")
    print(f"Classes: {n_classes} ({'Binary: Normal vs Abnormal' if n_classes == 2 else 'Multi-class'})")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='pretrained', 
                        choices=['pretrained', 'trained'],
                        help='Source of initial model')
    parser.add_argument('--model_path', type=str, 
                        default='../../FedIIC/outputs/FedIIC_binary__1_2.0_2.0/models/best_model.pth',
                        help='Path to trained model (if source=trained)')
    parser.add_argument('--n_classes', type=int, default=2,
                        help='Number of classes (2 for binary, 8 for multi-class)')
    
    args = parser.parse_args()
    
    if args.source == 'pretrained':
        init_from_pretrained(args.n_classes)
    else:
        init_from_trained(args.model_path, args.n_classes)
