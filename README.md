# Fashion-MNIST CNN

A PyTorch CNN that classifies clothing images into 10 classes, tuned with Optuna and tracked with MLflow.

## Data
Fashion-MNIST from torchvision: 54,000 training, 6,000 validation and 10,000 test images (28 x 28, grayscale).

## Model
- Two convolution blocks (Conv, ReLU, MaxPool), then a fully connected layer with dropout
- CrossEntropyLoss and the Adam optimizer
- Weight decay and early stopping to reduce overfitting

## Results
| | Baseline | Final model |
|---|---|---|
| Test accuracy | 91.86% | 91.85% |
| Test loss | 0.504 | 0.229 |

Accuracy is almost the same, but the final model overfits much less.

## Run
1. `pip install -r requirements.txt "sqlalchemy<2.1"`
2. `python tune.py` runs 15 Optuna trials
3. `python final_train.py` trains the baseline and the final model
4. `python predict.py` loads the model from MLflow and predicts
5. `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db` opens the MLflow UI

To open only the dashboard, no training is needed:
1. `pip install -r webapp/requirements.txt`
2. `streamlit run webapp/app.py`