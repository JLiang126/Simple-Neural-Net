import torch
import torch.nn as nn 

class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.fc1 = nn.Linear(2, 4)
        self.fc2 = nn.Linear(4, 1) # hidden layer to output of 1 

    # implicitly called when a tensor is passed through an instance of a nn, this is just a core feature of nn.Module
    def forward(self, x):
        x = torch.relu(self.fc1(x)) 
        x = self.fc2(x) # then becomes output
        return x