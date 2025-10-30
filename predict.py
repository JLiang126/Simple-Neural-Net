import torch
from model import NeuralNet 

MODEL_PATH = 'saved_weight/model_weights.pth'

# Loading model
model = NeuralNet() # make random model
state_dict = torch.load(MODEL_PATH) # load the saved weights from training
model.load_state_dict(state_dict) # insert the weights into the model

# Set the model to evaluation mode 
model.eval()

# Model equation 3*x + 2*y
test = torch.tensor([[5.0, 1.0]])
target = 17.0

# Use torch.no_grad() so pytorch dosen't lead the learning stuff
with torch.no_grad():
    prediction = model(test)

print(f"Target Value : {target} \nPredicted Value: {prediction.item():.2f}")