"""
Example usage of NeuroFlow
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

import neuroflow as nf


def create_sample_data():
    """Create sample data for demonstration"""
    # Create simple XOR-like dataset
    X = torch.randn(1000, 4)  # 1000 samples, 4 features
    y = torch.randint(0, 2, (1000,))  # Binary classification
    
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Also create validation data
    X_val = torch.randn(200, 4)
    y_val = torch.randint(0, 2, (200,))
    
    val_dataset = TensorDataset(X_val, y_val)
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    return dataloader, val_dataloader


def main():
    print("NeuroFlow Example")
    print("="*50)
    
    # Define a model using NeuroFlow syntax
    model_definition = """
    layer input_layer = Dense(in_features=4, out_features=64, activation='relu')
    layer hidden1 = Dense(in_features=64, out_features=32, activation='relu')
    layer hidden2 = Dense(in_features=32, out_features=16, activation='relu')
    layer output_layer = Dense(in_features=16, out_features=2, activation='softmax')
    
    # Define connections (for now, we're assuming sequential)
    input_layer -> hidden1 -> hidden2 -> output_layer
    
    # Training configuration
    train(optimizer='adam', epochs=5, lr=0.001, batch_size=32)
    """
    
    print("Model Definition:")
    print(model_definition)
    print()
    
    # Compile the model
    print("Compiling model...")
    compiled_model = nf.define_model(model_definition)
    print("Model compiled successfully!")
    print()
    
    # Create sample data
    print("Creating sample data...")
    train_loader, val_loader = create_sample_data()
    print("Data created successfully!")
    print()
    
    # Execute the model (train and evaluate)
    print("Training model...")
    model = nf.execute_model(compiled_model, data_loader=train_loader, train=True, eval_data_loader=val_loader)
    print("Model training completed!")
    print()
    
    # Manual verification - test inference
    print("Testing model inference...")
    model.eval()
    with torch.no_grad():
        sample_input = torch.randn(5, 4)  # 5 samples, 4 features
        output = model(sample_input)
        print(f"Input shape: {sample_input.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Sample output: {output[:3]}")  # First 3 outputs
    print()
    
    print("Example completed successfully!")


if __name__ == "__main__":
    main()