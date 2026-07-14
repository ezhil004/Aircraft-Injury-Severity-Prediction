# Aircraft Injury Severity Prediction

This repository contains the codebase for the project "Aircraft Injury Severity Prediction Using Deep Hybrid Framework" by Ezhilvendhan G and Safeeq Ahamed S.

## Models

The repository contains three deep learning architectures proposed and compared in the study for predicting aircraft injury severity based on structured aviation data:

- `lstm_mlp_model.py`: A hybrid architecture combining Long Short-Term Memory (LSTM) networks and Multi-Layer Perceptrons (MLP).
- `cnn_1d_gru_model.py`: A hybrid architecture combining 1-Dimensional Convolutional Neural Networks (CNN-1D) and Gated Recurrent Units (GRU).
- `resnet_gru_model.py`: The proposed novel hybrid architecture combining Residual Networks (ResNet) and Gated Recurrent Units (GRU). This model uses `keras_tuner` for hyperparameter optimization to achieve high predictive accuracy.

## Prerequisites

The models require the following Python libraries to run:
- pandas
- numpy
- scikit-learn
- matplotlib
- tensorflow
- keras-tuner

The scripts expect a dataset named `AirData.csv` in the root directory.
