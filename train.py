import torch 
import torch.nn as nn 
import torch.optim as optim
from model import NeuralNet

# Cooking data
x = torch.rand(100,2) # make 100 rows and 2 columns of rand data
y = 3*x[:,0] + 2*x[:,1] # this is [100]
y = y.view(-1,1) # transform into a tensor of 100 row and 1 column

# Load model and optimiser
model = NeuralNet()
optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(1000):
    # Forward pass
    loss = nn.MSELoss()(model(x), y)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

MODEL_PATH = 'saved_weight/model_weights.pth'
torch.save(model.state_dict(), MODEL_PATH)
