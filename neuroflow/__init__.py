"""
NeuroFlow - A declarative programming language for neural networks
"""

__version__ = "0.1.0"

from .core.compiler import compile_model
from .core.executor import execute_model
from .layers import *

def define_model(definition):
    """
    Main function to define a model using NeuroFlow syntax
    """
    compiled_model = compile_model(definition)
    return compiled_model