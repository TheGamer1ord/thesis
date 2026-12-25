"""
Old name. I split this into 3 files so it is easier to read:

    ids_net.py            the network class
    train_logistic.py     baseline
    train_neural_net.py   the neural net training loop

This file just points at those so old imports still work.
"""

from ids_net import SmallIDSNet
from train_logistic import make_class_weights as class_weights
from train_logistic import predict_logistic, train_logistic
from train_neural_net import predict_neural_net, predict_with_probs
from train_neural_net import train_neural_net

# old name
train_logistic_regression = train_logistic
predict_neural_net_proba = predict_with_probs
