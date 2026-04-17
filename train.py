# Importing stuff
import json
from nltk_utils import tokenize, stem, bag_of_words
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model import NeuralNet
# Opening the intents.json file
with open("intents.json", "r") as f:
    intents = json.load(f)
# Vars
all_words = []
tags = []
xy = []

for intent in intents["intents"]:
    tag = intent["tag"]
    tags.append(tag)
    for pattern in intent["patterns"]: # tokenizing patterns
        word = tokenize(pattern)
        all_words.extend(word)
        xy.append((word, tag))

ignore_words = ["?", "!", ".", ","]
all_words = [stem(word) for word in all_words if word not in ignore_words] # Stemmes the words and removes the words/symbols from ignore_words list
all_words = sorted(set(all_words)) # Removes duplicate words
tags = sorted(set(tags)) # Removes duplicate tags in case

X_train = []
Y_train = []

for (pattern_sentence, tag) in xy: # Adding training data
    bag = bag_of_words(pattern_sentence, all_words)
    X_train.append(bag)

    label = tags.index(tag)
    Y_train.append(label)  # CrossEntropyLoss
    
X_train = np.array(X_train)
Y_train = np.array(Y_train)

class ChatDataset(Dataset):
    def __init__(self):
        self.n_samples = len(X_train)
        self.x_data = X_train
        self.y_data = Y_train
    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]
    def __len__(self):
        return self.n_samples
    
# Hyperparameters
batch_size = 8
hidden_size = 8
output_size = len(tags)
input_size = len(X_train[0])
learning_rate = 0.001
num_epochs = 900

dataset = ChatDataset()
train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, num_workers=0)

# Creating model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = NeuralNet(input_size, hidden_size, output_size).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

for epoch in range(num_epochs):
    running_loss = 0
    correct_total = 0
    total_total = 0

    for (words, labels) in train_loader:
        words = words.to(device)
        labels = labels.to(device)

        # Forward
        output = model(words)
        loss = criterion(output, labels)

        # Track loss
        running_loss += loss.item()

        # Accuracy
        predicted = torch.argmax(output, dim=1)
        correct_total += (predicted == labels).sum().item()
        total_total += labels.size(0)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 100 == 0:
        accuracy = 100 * correct_total / total_total
        avg_loss = running_loss / len(train_loader)

        print(f"epoch {epoch+1}/{num_epochs}, "
              f"loss={avg_loss:.4f}, accuracy={accuracy:.2f}%")

print(f"Final data: epoch {epoch+1}/{num_epochs}, "
              f"loss={avg_loss:.4f}, accuracy={accuracy:.2f}%")

# Saving data
data = {
    "model_state": model.state_dict(),
    "input_size": input_size,
    "output_size": output_size,
    "hidden_size":hidden_size,
    "all_words": all_words,
    "tags": tags
}
# Saving the trained model
FILE = "data.pth"
torch.save(data, FILE)
print(f"TRAINING COMPLETE AND FILE SAVED TO: {FILE}")
