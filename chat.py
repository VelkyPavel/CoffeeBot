import random
import json
import torch
from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
with open("intents.json", "r") as f:
    intents = json.load(f)

FILE = "data.pth"
data = torch.load(FILE) # Loading the trained data

# Getting the values from other files
input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

# CHAT
bot_name = "Sam"
print("Let's chat! type 'quit' to exit")
while True:
    sentence = input("You: ")
    if sentence == "quit":
        break

    sentence = tokenize(sentence)
    x = bag_of_words(sentence, all_words)
    x = x.reshape(1, x.shape[0]) # Reshaping the bot
    x = torch.from_numpy(x)

    output = model(x)
    _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    # Softmax (raw to probs)
    probs = torch.softmax(output, dim=1)
    prob = probs[0][[predicted.item()]]
    
    if prob.item() > 0.5: # If prob higher than 50%, than do:
        for intent in intents["intents"]:
            if tag == intent["tag"]:
                print(f"{bot_name}: {random.choice(intent['responses'])}") # Func choosing rand what respond to use
    else:
        print(f"{bot_name}: Sorry, but I don't understand your request. Try to rephrase your request.")
