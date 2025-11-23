import torch


# preprocess parameters
max_length = 191
n_mfcc = 13

# network parameters
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
input_size = n_mfcc
hidden_size = 128
num_layer = 2
num_class = 8
batch_size = 32
num_epochs = 100
learning_rate = 0.01
