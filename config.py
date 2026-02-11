"""
Sentiment Analysis Configuration File

This file contains configuration settings for the Sentiment Analysis model.
"""

import os
from typing import Dict

class Config:
    """
    Configuration class for the Sentiment Analysis model.

    Attributes:
        model_name (str): Name of the model to use for sentiment analysis.
        batch_size (int): Batch size for training and inference.
        learning_rate (float): Learning rate for the optimizer.
        num_epochs (int): Number of epochs for training.
        data_dir (str): Directory containing the dataset.
        model_path (str): Path to save the trained model.
    """

    def __init__(self, 
                 model_name: str = 'bert-base-uncased', 
                 batch_size: int = 32, 
                 learning_rate: float = 1e-5, 
                 num_epochs: int = 5, 
                 data_dir: str = './data/', 
                 model_path: str = './models/'):
        """
        Initialize the configuration object.

        Args:
            model_name (str): Name of the model to use for sentiment analysis.
            batch_size (int): Batch size for training and inference.
            learning_rate (float): Learning rate for the optimizer.
            num_epochs (int): Number of epochs for training.
            data_dir (str): Directory containing the dataset.
            model_path (str): Path to save the trained model.
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.data_dir = data_dir
        self.model_path = model_path

    def validate_config(self) -> None:
        """
        Validate the configuration settings.

        Raises:
            ValueError: If any configuration setting is invalid.
        """
        # TODO: Add validation logic for each configuration setting

def get_config() -> Config:
    """
    Get the default configuration settings.

    Returns:
        Config: The default configuration object.
    """
    return Config()

# Define environment variables
if 'KUBEFLOW_API_KEY' in os.environ:
    KUBEFLOW_API_KEY = os.environ['KUBEFLOW_API_KEY']
else:
    raise ValueError("Environment variable KUBEFLOW_API_KEY is not set")

if 'KUBEFLOW_PROJECT_ID' in os.environ:
    KUBEFLOW_PROJECT_ID = os.environ['KUBEFLOW_PROJECT_ID']
else:
    raise ValueError("Environment variable KUBEFLOW_PROJECT_ID is not set")