"""
Sentiment Analysis Model using PyTorch

This module implements a simple deep learning model that analyzes customer reviews on sentiment.
"""

import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

class SentimentAnalysisModel(nn.Module):
    """
    PyTorch model implementation for sentiment analysis.

    Attributes:
        bert_model (BertModel): Pre-trained BERT model.
        dropout (nn.Dropout): Dropout layer for regularization.
        fc_layer (nn.Linear): Fully connected layer for output.
    """

    def __init__(self, batch_size: int, hidden_size: int, num_classes: int):
        """
        Initializes the sentiment analysis model.

        Args:
            batch_size (int): Batch size for training and inference.
            hidden_size (int): Hidden size of the BERT model.
            num_classes (int): Number of classes in the classification problem.
        """
        super(SentimentAnalysisModel, self).__init__()
        self.bert_model = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(0.1)  # 10% dropout rate
        self.fc_layer = nn.Linear(self.bert_model.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.tensor, attention_mask: torch.tensor):
        """
        Forward pass of the sentiment analysis model.

        Args:
            input_ids (torch.tensor): Input IDs for the BERT model.
            attention_mask (torch.tensor): Attention mask for the BERT model.

        Returns:
            torch.tensor: Output of the model (sentiment label).
        """
        # Get the output from the pre-trained BERT model
        outputs = self.bert_model(input_ids, attention_mask=attention_mask)
        
        # Apply dropout to the output
        outputs = self.dropout(outputs.last_hidden_state[:, 0, :])
        
        # Apply fully connected layer to get sentiment label
        output = self.fc_layer(outputs)
        
        return output

def train_model(model: SentimentAnalysisModel, device: torch.device, train_loader: torch.utils.data.DataLoader):
    """
    Trains the sentiment analysis model.

    Args:
        model (SentimentAnalysisModel): Model instance to be trained.
        device (torch.device): Device for training and inference.
        train_loader (torch.utils.data.DataLoader): Training data loader.
    """

    # Set the model to train mode
    model.train()
    
    # Initialize loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    
    for epoch in range(5):
        running_loss = 0.0
        
        # Iterate over the training data loader
        for batch in train_loader:
            input_ids, attention_mask, labels = batch
            
            # Move the inputs and labels to the device
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            
            # Zero the gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            # Backward and optimize
            loss.backward()
            optimizer.step()
            
            # Update the running loss
            running_loss += loss.item()
        
        # Print the epoch loss
        print(f'Epoch {epoch+1}, Loss: {running_loss / len(train_loader)}')

def inference(model: SentimentAnalysisModel, device: torch.device, test_loader: torch.utils.data.DataLoader):
    """
    Makes predictions on the test data.

    Args:
        model (SentimentAnalysisModel): Model instance to be used for inference.
        device (torch.device): Device for training and inference.
        test_loader (torch.utils.data.DataLoader): Test data loader.
    """

    # Set the model to evaluation mode
    model.eval()
    
    # Initialize lists to store predictions and labels
    predictions = []
    labels = []
    
    # Iterate over the test data loader
    with torch.no_grad():
        for batch in test_loader:
            input_ids, attention_mask, labels = batch
            
            # Move the inputs to the device
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            _, predicted = torch.max(outputs, 1)
            
            # Append predictions and labels
            predictions.extend(predicted.cpu().numpy())
            labels.extend(labels.cpu().numpy())
    
    # Print the accuracy and classification report
    print('Accuracy:', accuracy_score(labels, predictions))
    print('Classification Report:\n', classification_report(labels, predictions))
    print('Confusion Matrix:\n', confusion_matrix(labels, predictions))

if __name__ == '__main__':
    # Initialize the sentiment analysis model
    batch_size = 32
    hidden_size = 768
    num_classes = 2
    model = SentimentAnalysisModel(batch_size, hidden_size, num_classes)
    
    # Move the model to the device (GPU or CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # Initialize training and test data loaders
    train_loader = torch.utils.data.DataLoader(torch.load('train_data.pth'), batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.load('test_data.pth'), batch_size=batch_size, shuffle=False)
    
    # Train the model
    train_model(model, device, train_loader)
    
    # Make predictions on the test data
    inference(model, device, test_loader)