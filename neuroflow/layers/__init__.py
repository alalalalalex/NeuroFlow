"""
Layer definitions for NeuroFlow
"""

import torch.nn as nn


# Basic layer classes that map to PyTorch layers
class Dense(nn.Linear):
    """Dense layer (fully connected)"""
    def __init__(self, in_features, out_features=None, activation=None, **kwargs):
        # If out_features is not provided, use in_features
        if out_features is None:
            out_features = in_features
        super().__init__(in_features, out_features, **kwargs)
        self.activation = self._get_activation(activation)

    def forward(self, x):
        x = super().forward(x)
        if self.activation:
            x = self.activation(x)
        return x

    def _get_activation(self, activation_name):
        if activation_name is None:
            return None
        elif activation_name == 'relu':
            return nn.ReLU()
        elif activation_name == 'sigmoid':
            return nn.Sigmoid()
        elif activation_name == 'tanh':
            return nn.Tanh()
        elif activation_name == 'softmax':
            return nn.Softmax(dim=-1)
        elif activation_name == 'leaky_relu':
            return nn.LeakyReLU()
        else:
            return None  # No activation


class Conv2D(nn.Conv2d):
    """2D Convolutional layer"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, activation=None, **kwargs):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding, **kwargs)
        self.activation = self._get_activation(activation)

    def forward(self, x):
        x = super().forward(x)
        if self.activation:
            x = self.activation(x)
        return x

    def _get_activation(self, activation_name):
        if activation_name is None:
            return None
        elif activation_name == 'relu':
            return nn.ReLU()
        elif activation_name == 'sigmoid':
            return nn.Sigmoid()
        elif activation_name == 'tanh':
            return nn.Tanh()
        elif activation_name == 'softmax':
            return nn.Softmax(dim=-1)
        elif activation_name == 'leaky_relu':
            return nn.LeakyReLU()
        else:
            return None  # No activation


class MaxPool2D(nn.MaxPool2d):
    """2D Max Pooling layer"""
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__(kernel_size, stride=stride, padding=padding)


class AvgPool2D(nn.AvgPool2d):
    """2D Average Pooling layer"""
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__(kernel_size, stride=stride, padding=padding)


class LSTM(nn.LSTM):
    """LSTM layer"""
    def __init__(self, input_size, hidden_size, num_layers=1, activation=None, **kwargs):
        super().__init__(input_size, hidden_size, num_layers, batch_first=True, **kwargs)
        self.activation = self._get_activation(activation)

    def forward(self, x):
        x, (h_n, c_n) = super().forward(x)
        if self.activation:
            x = self.activation(x)
        return x, (h_n, c_n)

    def _get_activation(self, activation_name):
        if activation_name is None:
            return None
        elif activation_name == 'relu':
            return nn.ReLU()
        elif activation_name == 'sigmoid':
            return nn.Sigmoid()
        elif activation_name == 'tanh':
            return nn.Tanh()
        elif activation_name == 'softmax':
            return nn.Softmax(dim=-1)
        elif activation_name == 'leaky_relu':
            return nn.LeakyReLU()
        else:
            return None  # No activation


class Dropout(nn.Dropout):
    """Dropout layer"""
    def __init__(self, p=0.5):
        super().__init__(p=p)


class BatchNorm2d(nn.BatchNorm2d):
    """Batch Normalization for 2D inputs"""
    def __init__(self, num_features):
        super().__init__(num_features)


class Flatten(nn.Flatten):
    """Flatten layer"""
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__(start_dim=start_dim, end_dim=end_dim)


class Reshape(nn.Module):
    """Reshape layer"""
    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.view(*self.shape)


def get_layer_class(layer_type: str):
    """
    Get the appropriate layer class based on the type name
    """
    layer_map = {
        'Dense': Dense,
        'Linear': Dense,
        'Conv2D': Conv2D,
        'MaxPool2D': MaxPool2D,
        'AvgPool2D': AvgPool2D,
        'LSTM': LSTM,
        'Dropout': Dropout,
        'BatchNorm2d': BatchNorm2d,
        'Flatten': Flatten,
        'Reshape': Reshape
    }
    
    if layer_type in layer_map:
        return layer_map[layer_type]
    else:
        raise ValueError(f"Unknown layer type: {layer_type}")


# Export commonly used layers
__all__ = [
    'Dense', 'Conv2D', 'MaxPool2D', 'AvgPool2D', 'LSTM', 
    'Dropout', 'BatchNorm2d', 'Flatten', 'Reshape', 'get_layer_class'
]