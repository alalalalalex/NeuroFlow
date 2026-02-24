"""
Compiler module for NeuroFlow
Transforms NeuroFlow DSL into executable neural network models
"""

import ast
import re
from typing import Dict, Any, List
from ..layers import get_layer_class


class NeuroFlowCompiler:
    def __init__(self):
        self.layers = {}
        self.connections = []
        self.model_params = {}

    def parse_definition(self, definition: str) -> Dict[str, Any]:
        """
        Parse the NeuroFlow model definition string into an AST
        """
        # Remove comments and extra whitespace
        definition = re.sub(r'#.*', '', definition)
        definition = definition.strip()
        
        # Split into lines and process each component
        lines = [line.strip() for line in definition.split('\n') if line.strip()]
        
        parsed_components = {
            'layers': {},
            'connections': [],
            'model_params': {},
            'training_config': {}
        }
        
        current_block = None
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Identify blocks
            if line.startswith('model'):
                current_block = 'model'
            elif line.startswith('layer'):
                current_block = 'layer'
            elif line.startswith('train'):
                current_block = 'train'
            elif line.startswith('input') or line.startswith('output'):
                current_block = 'io'
            
            # Parse layer definitions
            if line.startswith('layer '):
                layer_def = self._parse_layer(line)
                parsed_components['layers'][layer_def['name']] = layer_def
            
            # Parse connections
            elif '->' in line:
                connection = self._parse_connection(line)
                parsed_components['connections'].append(connection)
            
            # Parse training configuration
            elif line.startswith('train'):
                train_config = self._parse_training_config(line)
                parsed_components['training_config'] = {**parsed_components['training_config'], **train_config}
        
        return parsed_components

    def _parse_layer(self, line: str) -> Dict[str, Any]:
        """
        Parse a layer definition line
        Example: "layer dense1 = Dense(128, activation='relu')"
        """
        # Match pattern: layer name = Type(params)
        match = re.match(r'layer\s+(\w+)\s*=\s*(\w+)\((.*)\)', line)
        if not match:
            raise ValueError(f"Invalid layer definition: {line}")
        
        name, layer_type, params_str = match.groups()
        
        # Parse parameters
        params = self._parse_params(params_str)
        
        return {
            'name': name,
            'type': layer_type,
            'params': params
        }

    def _parse_params(self, params_str: str) -> Dict[str, Any]:
        """
        Parse parameters from a string representation
        """
        # Handle both positional and keyword arguments
        params = {}
        
        # Split by comma, but respect parentheses and quotes
        param_parts = self._split_params(params_str)
        
        for part in param_parts:
            part = part.strip()
            if '=' in part and not part.startswith("'") and not part.startswith('"'):
                key, value = part.split('=', 1)
                key = key.strip()
                value = value.strip()
                
                # Evaluate the value safely
                try:
                    params[key] = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    # If evaluation fails, keep as string
                    params[key] = value
            else:
                # Positional argument - for now we'll skip these as our DSL uses keywords
                continue
        
        return params

    def _split_params(self, params_str: str) -> List[str]:
        """
        Split parameters respecting nested parentheses and quotes
        """
        parts = []
        current_part = ""
        paren_depth = 0
        quote_char = None
        
        i = 0
        while i < len(params_str):
            char = params_str[i]
            
            if quote_char is None and char in ['"', "'"]:
                quote_char = char
                current_part += char
            elif char == quote_char:
                quote_char = None
                current_part += char
            elif quote_char is None:
                if char == '(':
                    paren_depth += 1
                    current_part += char
                elif char == ')':
                    paren_depth -= 1
                    current_part += char
                elif char == ',' and paren_depth == 0:
                    parts.append(current_part.strip())
                    current_part = ""
                else:
                    current_part += char
            else:
                current_part += char
            
            i += 1
        
        if current_part.strip():
            parts.append(current_part.strip())
        
        return parts

    def _parse_connection(self, line: str) -> Dict[str, str]:
        """
        Parse a connection definition
        Example: "input_layer -> hidden_layer -> output_layer"
        """
        layers = [layer.strip() for layer in line.split('->')]
        connections = []
        
        for i in range(len(layers) - 1):
            connections.append({
                'from': layers[i],
                'to': layers[i + 1]
            })
        
        return connections

    def _parse_training_config(self, line: str) -> Dict[str, Any]:
        """
        Parse training configuration
        Example: "train(optimizer='adam', epochs=10, batch_size=32)"
        """
        # Extract parameters from train() call
        match = re.search(r'train\((.*)\)', line)
        if not match:
            return {}
        
        params_str = match.group(1)
        return self._parse_params(params_str)

    def compile(self, definition: str):
        """
        Compile the NeuroFlow definition into a model
        """
        parsed = self.parse_definition(definition)
        
        # Create layer instances
        layers = {}
        for layer_name, layer_info in parsed['layers'].items():
            layer_class = get_layer_class(layer_info['type'])
            layer_instance = layer_class(**layer_info['params'])
            layers[layer_name] = layer_instance
        
        # Store connections
        connections = parsed['connections']
        
        # Return a dictionary representing the compiled model
        return {
            'layers': layers,
            'connections': connections,
            'training_config': parsed['training_config']
        }


def compile_model(definition: str):
    """
    Public API function to compile a NeuroFlow model definition
    """
    compiler = NeuroFlowCompiler()
    return compiler.compile(definition)