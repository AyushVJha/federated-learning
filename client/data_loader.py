"""Data loader with non-IID distribution"""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
from typing import List
from loguru import logger


def load_mnist(data_dir="./data"):
    """Load MNIST dataset"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    
    return train_dataset, test_dataset


def create_non_iid_partitions(dataset, num_clients: int, alpha: float = 0.5) -> List[Subset]:
    """Create non-IID partitions using Dirichlet distribution"""
    num_classes = 10
    num_samples = len(dataset)
    
    # Get indices for each class
    class_indices = [[] for _ in range(num_classes)]
    for idx, (_, target) in enumerate(dataset):
        class_indices[target].append(idx)
    
    # Shuffle within each class
    for indices in class_indices:
        np.random.shuffle(indices)
    
    # Dirichlet distribution
    client_indices = [[] for _ in range(num_clients)]
    
    for class_idx in range(num_classes):
        proportions = np.random.dirichlet(alpha * np.ones(num_clients))
        class_size = len(class_indices[class_idx])
        splits = (proportions * class_size).astype(int)
        splits[-1] = class_size - splits[:-1].sum()
        
        start = 0
        for client_idx, split in enumerate(splits):
            end = start + split
            client_indices[client_idx].extend(class_indices[class_idx][start:end])
            start = end
    
    # Create subsets
    client_datasets = []
    for indices in client_indices:
        np.random.shuffle(indices)
        client_datasets.append(Subset(dataset, indices))
    
    logger.info(f"Created {num_clients} non-IID partitions (alpha={alpha})")
    return client_datasets


def create_dataloaders(dataset, num_clients: int, batch_size: int = 32, 
                      iid: bool = False, alpha: float = 0.5) -> List[DataLoader]:
    """Create dataloaders for all clients"""
    client_datasets = create_non_iid_partitions(dataset, num_clients, alpha)
    
    client_loaders = []
    for dataset_subset in client_datasets:
        loader = DataLoader(dataset_subset, batch_size=batch_size, 
                          shuffle=True, num_workers=2, pin_memory=True)
        client_loaders.append(loader)
    
    return client_loaders
