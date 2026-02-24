"""
Executor module for NeuroFlow
Executes compiled neural network models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, List
from collections import OrderedDict


class SequentialModel(nn.Module):
    """
    A sequential model that connects layers as defined in the NeuroFlow specification
    """
    def __init__(self, layers: OrderedDict, connections: List[Dict[str, str]]):
        super().__init__()
        
        # Store layers as a ModuleDict to register them properly
        self.layer_dict = nn.ModuleDict(layers)
        
        # Store connections for forward pass
        self.connections = connections
        
        # Determine the order of layers based on connections
        self.ordered_layers = self._determine_layer_order()
    
    def _determine_layer_order(self) -> List[str]:
        """
        Determine the order in which layers should be executed based on connections
        """
        # Simple topological sort based on connections
        # For now, assuming a simple sequential connection
        if len(self.connections) > 0:
            # Flatten connections to get layer names in order
            ordered = []
            visited = set()
            
            # Start from the first layer in the first connection
            if isinstance(self.connections[0], list):
                for conn in self.connections[0]:
                    if conn['from'] not in visited:
                        ordered.append(conn['from'])
                        visited.add(conn['from'])
                    if conn['to'] not in visited:
                        ordered.append(conn['to'])
                        visited.add(conn['to'])
            else:
                # Handle flat connections list
                for conn in self.connections:
                    if isinstance(conn, list):
                        for c in conn:
                            if c['from'] not in visited:
                                ordered.append(c['from'])
                                visited.add(c['from'])
                            if c['to'] not in visited:
                                ordered.append(c['to'])
                                visited.add(c['to'])
                    else:
                        if conn['from'] not in visited:
                            ordered.append(conn['from'])
                            visited.add(conn['from'])
                        if conn['to'] not in visited:
                            ordered.append(conn['to'])
                            visited.add(conn['to'])
            
            return ordered
        else:
            # If no connections specified, just return layer names
            return list(self.layer_dict.keys())
    
    def forward(self, x):
        """
        Forward pass through the connected layers
        """
        # Apply layers in order
        for layer_name in self.ordered_layers:
            layer = self.layer_dict[layer_name]
            x = layer(x)
        
        return x


class NeuroFlowExecutor:
    def __init__(self, compiled_model: Dict[str, Any]):
        self.compiled_model = compiled_model
        self.model = None
        self.optimizer = None
        self.criterion = None
    
    def build_model(self):
        """
        Build the actual PyTorch model from the compiled definition
        """
        layers = self.compiled_model['layers']
        connections = self.compiled_model['connections']
        
        # Convert NeuroFlow layers to PyTorch modules
        pytorch_layers = OrderedDict()
        for name, layer_spec in layers.items():
            pytorch_layers[name] = layer_spec  # Assuming layer_spec is already a PyTorch module
        
        # Create the sequential model
        self.model = SequentialModel(pytorch_layers, connections)
        
        return self.model
    
    def setup_training(self, training_config: Dict[str, Any]):
        """
        Setup optimizer and loss function based on training config
        """
        if not self.model:
            self.build_model()
        
        # Set up optimizer
        optimizer_name = training_config.get('optimizer', 'sgd').lower()
        learning_rate = training_config.get('lr', training_config.get('learning_rate', 0.001))
        
        if optimizer_name == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate)
        elif optimizer_name == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer_name == 'rmsprop':
            self.optimizer = optim.RMSprop(self.model.parameters(), lr=learning_rate)
        else:
            # Default to SGD
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate)
        
        # Set up loss function (assuming classification for now)
        self.criterion = nn.CrossEntropyLoss()
    
    def train(self, data_loader, epochs: int = 10):
        """
        Train the model
        """
        if not self.optimizer or not self.criterion:
            training_config = self.compiled_model.get('training_config', {})
            # Set defaults if not specified
            if 'epochs' not in training_config:
                training_config['epochs'] = epochs
            self.setup_training(training_config)
        
        self.model.train()
        
        for epoch in range(epochs):
            running_loss = 0.0
            for batch_idx, (data, target) in enumerate(data_loader):
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Forward pass
                output = self.model(data)
                
                # Calculate loss
                loss = self.criterion(output, target)
                
                # Backward pass
                loss.backward()
                
                # Update weights
                self.optimizer.step()
                
                running_loss += loss.item()
                
                if batch_idx % 100 == 0:
                    print(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.6f}')
            
            print(f'Epoch {epoch+1} completed, Average Loss: {running_loss / len(data_loader):.6f}')
    
    def evaluate(self, data_loader):
        """
        Evaluate the model
        """
        if not self.model:
            self.build_model()
        
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                outputs = self.model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        accuracy = 100 * correct / total
        print(f'Accuracy: {accuracy:.2f}%')
        return accuracy


def execute_model(compiled_model: Dict[str, Any], data_loader=None, train: bool = True, eval_data_loader=None):
    """
    Public API function to execute a compiled NeuroFlow model
    """
    executor = NeuroFlowExecutor(compiled_model)
    
    if train and data_loader:
        # Get epochs from training config or default to 10
        epochs = compiled_model.get('training_config', {}).get('epochs', 10)
        executor.train(data_loader, epochs)
    
    if eval_data_loader:
        executor.evaluate(eval_data_loader)
    
    return executor.model