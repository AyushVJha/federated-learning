"""Federated Averaging Aggregator"""
import torch
from typing import List, Dict
from loguru import logger


class FedAvgAggregator:
    """Federated Averaging Aggregator"""
    
    def __init__(self):
        self.round_number = 0
    
    def aggregate(self, client_updates: List[Dict[str, torch.Tensor]], 
                 client_samples: List[int]) -> Dict[str, torch.Tensor]:
        """Aggregate client model updates"""
        if not client_updates:
            raise ValueError("No client updates to aggregate")
        
        self.round_number += 1
        total_samples = sum(client_samples)
        
        logger.info(f"Round {self.round_number}: Aggregating {len(client_updates)} clients, {total_samples} samples")
        
        # Initialize aggregated parameters
        aggregated_params = {}
        param_names = client_updates[0].keys()
        
        # Weighted averaging
        for param_name in param_names:
            client_params = torch.stack([update[param_name] for update in client_updates])
            weights = torch.tensor(client_samples, dtype=torch.float32, device=client_params.device)
            weights = weights / total_samples
            weights = weights.view(-1, *([1] * (client_params.dim() - 1)))
            aggregated_params[param_name] = (client_params * weights).sum(dim=0)
        
        logger.success(f"Aggregation complete for round {self.round_number}")
        return aggregated_params
