import torch
import torch.nn as nn

class NeuralNet(nn.Module): # Creating the neural network (brain of ai)
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.15) # Dropout (disables 2.3% of neurons per forward)
        
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)

        out = self.dropout(out)
        # print("Dropout applied:", (out == 0).sum().item())

        out = self.l2(out)
        out = self.relu(out)

        out = self.dropout(out)
        # print("Dropout again:", (out == 0).sum().item())

        out = self.l3(out)
        return out



