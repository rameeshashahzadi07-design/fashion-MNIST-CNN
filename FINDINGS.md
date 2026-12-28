# Findings

- Optuna ran 15 trials. The best was trial_0 with 92.40% validation accuracy.
- The final model reaches 91.85% test accuracy. The baseline reaches 91.86%.
- The final model's test loss is 0.229, compared with 0.504 for the baseline, so its probabilities are more reliable.
- The baseline overfits after epoch 8: validation loss rises from 0.214 to 0.424 while training loss keeps falling.
- Early stopping ended the final run at epoch 12 and restored the weights from epoch 8.
- Trouser is the easiest class (F1 0.990). Shirt is the hardest (F1 0.777).
- The largest confusion is 105 T-shirts predicted as Shirt.