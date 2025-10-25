import torch 
import torch.nn as nn 
import torch.optim as optim

# Randomised data with a clear pattern of 3* the first column + 2* the second column

x = torch.rand(100,2) # make 100 rows and 2 columns of rand data
y = 3*x[:,0] + 2*x[:,1] # this is [100]
y = y.view(-1,1) # transform into a tensor of 100 row and 1 column

class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.fc1 = nn.Linear(2, 5) # first layer input of 2 to hidden layer of 5
        self.fc2 = nn.Linear(5, 1) # hidden layer to output of 1 

    # implicitly called when a tensor is passed through an instance of a nn, this is just a core feature of nn.Module
    def forward(self, x):
        x = torch.relu(self.fc1(x)) # Only relu here because the final pass is the output
        x = self.fc2(x) # then becomes output
        return x
    
model = NeuralNet()

optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(10):
    # Forward pass
    loss = nn.MSELoss()(model(x), y)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

file_path = "model.pth"
torch.save(model.state_dict(), file_path)

# after trainging the NN will have learnt f(x,y) = 3*x + 2*y or something close to that
# to test how close it is we inpu 4.0 and 2.0 which should output 16 we can then calculate error
test_x = torch.tensor([[4.0, 2.0]])
pred_y = model(test_x)
print(f"Prediction for x=4: {pred_y.item():.2f}")

