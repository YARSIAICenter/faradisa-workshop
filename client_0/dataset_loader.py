"""
Custom Dataset Loader untuk FL Client
Sesuaikan dengan struktur data lokal Anda

UPDATED: Support train/val split untuk fair comparison dengan Centralized Training
"""
import os
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class LocalDataset(Dataset):
    """
    Dataset loader untuk data lokal client
    
    Struktur folder yang didukung:
    
    Option 1 - Folder per kelas:
    data_dir/
    ├── class_0/
    │   ├── image1.jpg
    │   └── image2.jpg
    ├── class_1/
    │   └── image3.jpg
    └── ...
    
    Option 2 - CSV + Folder gambar:
    data_dir/
    ├── labels.csv  (columns: filename, label)
    └── images/
        ├── image1.jpg
        └── image2.jpg
    
    Parameters:
    -----------
    data_dir : str
        Path ke folder data
    transform : callable, optional
        Transform untuk gambar
    mode : str, optional
        'all' = semua data, 'train' = 85% data, 'val' = 15% data
    seed : int, optional
        Random seed untuk reproducible split
    """
    
    def __init__(self, data_dir, transform=None, mode='all', seed=42):
        self.data_dir = data_dir
        self.transform = transform
        self.mode = mode
        self.seed = seed
        self.samples = []  # List of (image_path, label)
        
        # Load semua data terlebih dahulu
        all_samples = []
        
        # Cek struktur folder
        if os.path.exists(os.path.join(data_dir, 'labels.csv')):
            all_samples = self._load_from_csv()
        else:
            all_samples = self._load_from_folders()
        
        # Apply train/val split jika diperlukan
        if mode in ['train', 'val']:
            all_samples = self._apply_split(all_samples, mode)
        
        self.samples = all_samples
        print(f"Loaded {len(self.samples)} samples from {data_dir} (mode={mode})")
    
    def _load_from_folders(self):
        """Load dari struktur folder per kelas"""
        samples = []
        class_folders = sorted([
            d for d in os.listdir(self.data_dir) 
            if os.path.isdir(os.path.join(self.data_dir, d))
        ])
        
        for label, class_folder in enumerate(class_folders):
            class_path = os.path.join(self.data_dir, class_folder)
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(class_path, img_name)
                    samples.append((img_path, label))
        
        return samples
    
    def _load_from_csv(self):
        """Load dari CSV file"""
        samples = []
        csv_path = os.path.join(self.data_dir, 'labels.csv')
        images_dir = os.path.join(self.data_dir, 'images')
        
        df = pd.read_csv(csv_path)
        
        for _, row in df.iterrows():
            img_path = os.path.join(images_dir, row['filename'])
            if os.path.exists(img_path):
                samples.append((img_path, int(row['label'])))
        
        return samples
    
    def _apply_split(self, samples, mode):
        """
        Apply train/val split (85% / 15%) - sama dengan Centralized Training
        """
        np.random.seed(self.seed)
        
        # Shuffle indices
        n_samples = len(samples)
        indices = np.random.permutation(n_samples)
        
        # Split 85% train, 15% val
        train_size = int(0.85 * n_samples)
        
        if mode == 'train':
            selected_indices = indices[:train_size]
        else:  # val
            selected_indices = indices[train_size:]
        
        return [samples[i] for i in selected_indices]
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self):
        """Get distribusi kelas"""
        from collections import Counter
        labels = [label for _, label in self.samples]
        return Counter(labels)


class TestDataset(Dataset):
    """
    Dataset untuk Test Set terpisah (ISIC_2019_Test_Binary)
    Untuk FAIR COMPARISON dengan Centralized Training
    
    Struktur folder:
    data_dir/
    ├── labels.csv  (columns: filename, label)
    └── images/
        ├── image1.jpg
        └── image2.jpg
    """
    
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
        
        print(f"Loaded {len(self.samples)} test samples from {data_dir}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self):
        """Get distribusi kelas"""
        from collections import Counter
        labels = [label for _, label in self.samples]
        return Counter(labels)
