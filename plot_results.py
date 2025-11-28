import matplotlib.pyplot as plt

rounds = list(range(1, 11))
accuracy = [95.65, 98.43, 98.85, 98.94, 99.12, 99.21, 99.19, 99.20, 99.28, 99.28]

plt.figure(figsize=(10, 6))
plt.plot(rounds, accuracy, 'b-o', linewidth=2, markersize=8)
plt.xlabel('Federated Round', fontsize=12)
plt.ylabel('Global Model Accuracy (%)', fontsize=12)
plt.title('Federated Learning Convergence', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.ylim(94, 100)
plt.savefig('federated_learning_results.png', dpi=300, bbox_inches='tight')
print("Saved: federated_learning_results.png")
