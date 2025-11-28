"""Simple Federated Learning Demo"""
import torch
from torch.utils.data import DataLoader
import yaml
from loguru import logger

from models.simple_cnn import SimpleCNN
from client.data_loader import load_mnist, create_dataloaders
from client.trainer import ClientTrainer
from server.aggregator import FedAvgAggregator

logger.info("Starting Federated Learning Demo")

# Load config
with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

# Setup
device = config["client"]["device"] if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")

# Load data
logger.info("Loading MNIST...")
train_dataset, test_dataset = load_mnist()
client_loaders = create_dataloaders(
    train_dataset,
    num_clients=config["data"]["num_clients"],
    batch_size=config["client"]["batch_size"],
    iid=config["data"]["iid"],
    alpha=config["data"]["alpha"]
)
test_loader = DataLoader(test_dataset, batch_size=128)

# Initialize
logger.info("Initializing global model...")
global_model = SimpleCNN()
aggregator = FedAvgAggregator()

# Federated training
num_rounds = config["server"]["num_rounds"]
logger.info(f"Starting {num_rounds} rounds of federated learning")

for round_num in range(num_rounds):
    logger.info(f"\n{'='*60}")
    logger.info(f"Round {round_num + 1}/{num_rounds}")
    logger.info(f"{'='*60}")
    
    # Client training
    client_updates = []
    client_samples = []
    
    for client_id in range(config["data"]["num_clients"]):
        # Create trainer with global model
        model = SimpleCNN()
        model.load_state_dict(global_model.state_dict())
        trainer = ClientTrainer(model, device=device, 
                              learning_rate=config["client"]["learning_rate"])
        
        # Train locally
        logger.info(f"Client {client_id} training...")
        metrics = trainer.train(
            client_loaders[client_id],
            epochs=config["client"]["local_epochs"],
            verbose=False
        )
        
        # Collect updates
        client_updates.append(trainer.get_parameters())
        client_samples.append(metrics['num_samples'])
        logger.info(f"Client {client_id}: Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.2f}%")
    
    # Aggregate
    logger.info("Aggregating updates...")
    global_params = aggregator.aggregate(client_updates, client_samples)
    global_model.load_state_dict(global_params)
    
    # Evaluate global model
    logger.info("Evaluating global model...")
    evaluator = ClientTrainer(global_model, device=device)
    loss, acc = evaluator.evaluate(test_loader)
    logger.success(f"Global Model: Loss={loss:.4f}, Accuracy={acc:.2f}%")

logger.success("\nFederated Learning Complete!")
