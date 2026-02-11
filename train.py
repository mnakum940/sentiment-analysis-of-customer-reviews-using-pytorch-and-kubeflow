"""
Train Sentiment Analysis Model using PyTorch and Kubeflow.

This script trains a simple deep learning model that analyzes customer reviews on sentiment.
"""

import os
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Define constants
MODEL_DIR = 'model'
DATA_DIR = 'data'
MAX_SEQUENCE_LENGTH = 200

def load_data():
    """
    Load customer review data from CSV file.

    Returns:
        df (pd.DataFrame): Loaded customer review data.
    """
    try:
        # Load data from CSV file
        df = pd.read_csv(os.path.join(DATA_DIR, 'customer_reviews.csv'))
        
        # Preprocess text data
        df['review'] = df['review'].apply(lambda x: x.lower())
        
        return df
    
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        raise
    
    except pd.errors.EmptyDataError as e:
        print(f"Error loading data: {e}")
        raise

def create_tokenizer(df):
    """
    Create a tokenizer for text data.

    Args:
        df (pd.DataFrame): Loaded customer review data.

    Returns:
        tokenizer (Tokenizer): Created tokenizer.
    """
    # Initialize tokenizer
    tokenizer = Tokenizer(num_words=5000)
    
    # Fit tokenizer to text data
    tokenizer.fit_on_texts(df['review'])
    
    return tokenizer

def encode_text(tokenizer, df):
    """
    Encode text data using the tokenizer.

    Args:
        tokenizer (Tokenizer): Created tokenizer.
        df (pd.DataFrame): Loaded customer review data.

    Returns:
        X (list): Encoded text data.
        y (list): Corresponding labels.
    """
    # Convert text to sequences
    X = tokenizer.texts_to_sequences(df['review'])
    
    # Pad sequences to maximum length
    X = pad_sequences(X, maxlen=MAX_SEQUENCE_LENGTH)
    
    # Get corresponding labels
    y = df['label']
    
    return X, y

def train_model(model, device, X_train, y_train):
    """
    Train the sentiment analysis model.

    Args:
        model (nn.Module): Sentiment analysis model.
        device (torch.device): Device for training (GPU or CPU).
        X_train (tensor): Training text data.
        y_train (tensor): Corresponding labels for training text data.

    Returns:
        model (nn.Module): Trained sentiment analysis model.
    """
    try:
        # Move model to device
        model.to(device)
        
        # Set model to training mode
        model.train()
        
        # Initialize optimizer and loss function
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = torch.nn.CrossEntropyLoss()
        
        # Train model
        for epoch in range(5):
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(X_train)
            loss = loss_fn(outputs, y_train)
            
            # Backward pass
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
        
        return model
    
    except Exception as e:
        print(f"Error training model: {e}")
        raise

def evaluate_model(model, device, X_val, y_val):
    """
    Evaluate the trained sentiment analysis model.

    Args:
        model (nn.Module): Trained sentiment analysis model.
        device (torch.device): Device for evaluation (GPU or CPU).
        X_val (tensor): Validation text data.
        y_val (tensor): Corresponding labels for validation text data.

    Returns:
        accuracy (float): Evaluation accuracy.
    """
    try:
        # Move model to device
        model.to(device)
        
        # Set model to evaluation mode
        model.eval()
        
        # Initialize lists for predictions and true labels
        predictions = []
        true_labels = []
        
        # Evaluate model on validation data
        with torch.no_grad():
            for X_val_i, y_val_i in zip(X_val, y_val):
                # Forward pass
                outputs = model(X_val_i)
                
                # Get predicted label
                _, pred = torch.max(outputs, dim=1)
                
                # Append predictions and true labels
                predictions.extend(pred.cpu().numpy())
                true_labels.extend(y_val_i.cpu().numpy())
        
        # Calculate evaluation accuracy
        accuracy = accuracy_score(true_labels, predictions)
        
        return accuracy
    
    except Exception as e:
        print(f"Error evaluating model: {e}")
        raise

def main():
    # Load data
    df = load_data()
    
    # Create tokenizer
    tokenizer = create_tokenizer(df)
    
    # Encode text data
    X, y = encode_text(tokenizer, df)
    
    # Split data into training and validation sets
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define model architecture (TODO: implement a more complex model)
    class SentimentAnalysisModel(nn.Module):
        def __init__(self):
            super(SentimentAnalysisModel, self).__init__()
            self.embedding = nn.Embedding(5000, 128)
            self.fc1 = nn.Linear(128, 64)
            self.fc2 = nn.Linear(64, 2)
        
        def forward(self, x):
            x = self.embedding(x)
            x = torch.relu(self.fc1(x))
            outputs = self.fc2(x)
            return outputs
    
    model = SentimentAnalysisModel()
    
    # Train model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = train_model(model, device, X_train, y_train)
    
    # Evaluate model
    accuracy = evaluate_model(model, device, X_val, y_val)
    
    print(f"Model Evaluation Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    main()