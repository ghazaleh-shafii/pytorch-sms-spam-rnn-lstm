# PyTorch SMS Spam Classification (RNN vs. LSTM)

Hands-on PyTorch notebook comparing single-layer RNN and LSTM classifiers on the SMS Spam Collection dataset.

- Dataset: SMS Spam Collection via `kagglehub` (`uciml/sms-spam-collection-dataset`), deduplicated and split 70/15/15.
- Models: `RNNClassifier` and `LSTMClassifier` (embedding size 64, hidden size 64, vocab size 5,000) trained for 6 epochs on CPU with `BCEWithLogitsLoss`.
- Result: LSTM selected by validation F1 (~0.888), achieving ~0.872 F1 on the test set.
