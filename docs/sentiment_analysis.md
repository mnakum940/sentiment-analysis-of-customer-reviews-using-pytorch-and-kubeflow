# sentiment_analysis.py

"""
Sentiment Analysis of Customer Reviews using PyTorch and Kubeflow
==============================================================
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
import numpy as np

# Define a custom dataset class for customer reviews
class CustomerReviewDataset(Dataset):
    """
    A custom dataset class for customer reviews.
    
    Attributes:
        reviews (list): List of customer review texts.
        labels (list): List of sentiment labels (0: Negative, 1: Positive).
    """

    def __init__(self, reviews, labels):
        self.reviews = reviews
        self.labels = labels

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, idx):
        review = self.reviews[idx]
        label = self.labels[idx]

        # Preprocess the review text
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        inputs = tokenizer(review, return_tensors='pt', max_length=512, padding='max_length', truncation=True)
        attention_mask = inputs['attention_mask'].squeeze(0)

        # Convert label to integer (0: Negative, 1: Positive)
        if label == 'Negative':
            label = 0
        elif label == 'Positive':
            label = 1

        return {
            'review': review,
            'label': torch.tensor(label),
            'attention_mask': attention_mask
        }

# Define a simple deep learning model for sentiment analysis
class SentimentAnalysisModel(nn.Module):
    """
    A simple deep learning model for sentiment analysis.
    
    Attributes:
        bert_model (BertModel): Pre-trained BERT model.
        dropout (nn.Dropout): Dropout layer.
        output_layer (nn.Linear): Output layer with sigmoid activation function.
    """

    def __init__(self, num_classes=2):
        super(SentimentAnalysisModel, self).__init__()
        self.bert_model = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(0.1)
        self.output_layer = nn.Linear(self.bert_model.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        # Get output from pre-trained BERT model
        outputs = self.bert_model(input_ids, attention_mask=attention_mask)
        
        # Apply dropout layer
        pooled_output = self.dropout(outputs.pooler_output)
        
        # Pass through output layer
        return self.output_layer(pooled_output)

# Main function for sentiment analysis
def analyze_sentiment(reviews, labels):
    """
    Perform sentiment analysis on customer reviews.
    
    Parameters:
        reviews (list): List of customer review texts.
        labels (list): List of sentiment labels (0: Negative, 1: Positive).
        
    Returns:
        prediction (int): Sentiment prediction (0: Negative, 1: Positive).
    """

    # Split data into training and testing sets
    train_reviews, test_reviews, train_labels, test_labels = train_test_split(reviews, labels, test_size=0.2, random_state=42)

    # Create dataset instances
    train_dataset = CustomerReviewDataset(train_reviews, train_labels)
    test_dataset = CustomerReviewDataset(test_reviews, test_labels)

    # Create data loaders for training and testing sets
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model, optimizer, and loss function
    num_classes = 2
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SentimentAnalysisModel(num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    criterion = nn.CrossEntropyLoss()

    # Train the model
    for epoch in range(5):
        model.train()
        total_loss = 0
        for batch in train_loader:
            input_ids, attention_mask, labels = batch
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            
            # Zero the gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f'Epoch {epoch+1}, Loss: {total_loss / len(train_loader)}')

    # Make predictions on test set
    model.eval()
    test_predictions = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids, attention_mask, labels = batch
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            _, predicted = torch.max(outputs, dim=1)
            
            # Append prediction to list
            test_predictions.extend(predicted.cpu().numpy())

    # Convert predictions to sentiment labels
    predictions = np.array(test_predictions)
    predictions = np.where(predictions == 0, 'Negative', 'Positive')

    return predictions

# TODO: Implement feature extraction from reviews using BERT embeddings
# TODO: Use pre-trained BERT model for faster inference