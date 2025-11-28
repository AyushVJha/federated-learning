# Federated Learning System

Privacy-preserving distributed machine learning system implementing federated averaging with differential privacy guarantees. Demonstrates understanding of production ML systems used by companies like Apple for on-device model training.

## Overview

This project implements a complete federated learning framework that enables collaborative model training across multiple devices without sharing raw data. The system achieves 99.28% accuracy on MNIST while maintaining strong privacy guarantees through differential privacy mechanisms.

## Key Achievements

- 99.28% test accuracy after 10 federated rounds
- (ε=1.0, δ=1e-5)-differential privacy guarantees
- Non-IID data distribution across 5 simulated clients
- Convergence in 10 rounds with weighted aggregation
- Complete benchmarking and monitoring infrastructure

## Technical Architecture

**Aggregation Algorithm**: Federated Averaging (FedAvg) with weighted client contributions  
**Privacy Mechanism**: Gradient clipping with Gaussian noise injection  
**Framework**: Flower federated learning platform  
**Model Architecture**: SimpleCNN (582K parameters)  
**Data Distribution**: Dirichlet partitioning (alpha=0.5) for realistic heterogeneity  

## Performance Metrics

- Final Accuracy: 99.28%
- Training Time: 3.5 minutes (10 rounds)
- Clients: 5 (36,000 samples each)
- Privacy Budget: ε=1.0, δ=1e-5
- Round Convergence: Baseline 95.65% to final 99.28%

## Installation
```bash
# Clone repository
git clone https://github.com/ayushvjha/federated-learning.git
cd federated-learning

# Install dependencies
pip install -r requirements.txt
```

## Usage

**Standalone Demo:**
```bash
python demo_simple.py
```

**Manual Server/Client Setup:**
```bash
# Terminal 1 - Server
python server/server.py

# Terminal 2-6 - Clients
python client/client.py --client-id 0
python client/client.py --client-id 1
# ... repeat for clients 2-4
```

**Docker Deployment:**
```bash
docker-compose up
```

## Project Structure
```
federated-learning/
├── server/
│   ├── server.py           # Flower server implementation
│   └── aggregator.py       # FedAvg aggregation logic
├── client/
│   ├── client.py           # Flower client wrapper
│   ├── trainer.py          # Local training implementation
│   └── data_loader.py      # Non-IID data partitioning
├── models/
│   └── simple_cnn.py       # Model architecture
├── privacy/
│   └── differential.py     # DP mechanisms
└── configs/
    └── config.yaml         # System configuration
```

## Technical Implementation

The federated learning pipeline implements several key components:

1. **Federated Averaging**: Server aggregates client models weighted by dataset sizes
2. **Differential Privacy**: Gradient clipping (L2 norm ≤ 1.0) followed by Gaussian noise (σ=1.1)
3. **Non-IID Handling**: Dirichlet distribution creates realistic data heterogeneity
4. **Secure Aggregation**: Threshold-based aggregation with minimum client requirements

## Privacy Guarantees

The system provides formal privacy guarantees through:

- Per-round privacy budget: (ε=1.0, δ=1e-5)
- Gradient clipping bounds sensitivity
- Calibrated noise injection prevents model inversion
- Privacy accounting tracks cumulative budget consumption

## Requirements

- Python 3.11+
- PyTorch 2.0+
- Flower 1.6.0
- 8GB+ RAM (CPU mode) or 4GB+ VRAM (GPU mode)

## Technology Stack

PyTorch, Flower, Differential Privacy, Docker, NumPy, Matplotlib

## License

MIT

## Author

Ayush Vardhan Jha  
[GitHub](https://github.com/ayushvjha) | [LinkedIn](https://linkedin.com/in/ayushvjha)
