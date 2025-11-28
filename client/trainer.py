"""Local client trainer"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict
from loguru import logger


class ClientTrainer:
    """Local trainer for federated client"""
    
    def __init__(self, model: nn.Module, device: str = "cuda", 
                 learning_rate: float = 0.01, momentum: float = 0.9):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=momentum)
    
    def train(self, train_loader: DataLoader, epochs: int = 5, 
             verbose: bool = False) -> Dict[str, float]:
        """Train model locally"""
        self.model.train()
        
        total_loss = 0.0
        total_samples = 0
        correct = 0
        
        for epoch in range(epochs):
            for data, target in train_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item() * data.size(0)
                total_samples += data.size(0)
                
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        
        avg_loss = total_loss / total_samples
        accuracy = 100.0 * correct / total_samples
        
        if verbose:
            logger.info(f"Training: Loss={avg_loss:.4f}, Acc={accuracy:.2f}%")
        
        return {"loss": avg_loss, "accuracy": accuracy, "num_samples": total_samples}
    
    def evaluate(self, test_loader: DataLoader):
        """Evaluate model"""
        self.model.eval()
        
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                test_loss += loss.item() * data.size(0)
                total += data.size(0)
                
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        
        avg_loss = test_loss / total
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def get_parameters(self) -> Dict[str, torch.Tensor]:
        """Get model parameters"""
        return {name: param.data.clone() for name, param in self.model.named_parameters()}
    
    def set_parameters(self, parameters: Dict[str, torch.Tensor]):
        """Set model parameters"""
        state_dict = self.model.state_dict()
        state_dict.update(parameters)
        self.model.load_state_dict(state_dict)
