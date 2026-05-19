import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"

class SAE(nn.Module):
    def __init__(self, input_dim, expansion_factor):
        super(SAE, self).__init__()
        self.hidden_dim = input_dim * expansion_factor
        # self.encoder = nn.Linear(input_dim, self.hidden_dim)
        # self.decoder = nn.Linear(self.hidden_dim, input_dim)

        self.W_enc = nn.Parameter(torch.empty(input_dim, self.hidden_dim))
        self.b_enc = nn.Parameter(torch.zeros(self.hidden_dim))
        self.W_dec = nn.Parameter(torch.empty(self.hidden_dim, input_dim))
        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        nn.init.kaiming_uniform_(self.W_enc, nonlinearity='relu')
        with torch.no_grad():
                self.W_dec.copy_(self.W_enc.T) #Acho que a ideia é tentar fazer com que W seja próxima de ortogonal
                self._normalize_decoder()

    def _normalize_decoder(self):
        with torch.no_grad():
            norms = torch.norm(self.W_dec, dim=1, keepdim=True)
            self.W_dec.data = self.W_dec.data / (norms + 1e-8)

    def encode(self, x):
        #x_centered = x - torch.mean(x, dim=0, keepdim=True)
        x_centered = x
        sparse_activation = F.relu((x_centered @ self.W_enc) + self.b_enc)
        return sparse_activation
    
    def decode(self, sparse_activation):
        return (sparse_activation @ self.W_dec) + self.b_dec

    def forward(self, x):
        sparse_activation = self.encode(x)
        decoded = self.decode(sparse_activation)
        return decoded
    

def train_model(model, data_loader, optimizer, num_epochs, lambd=0.1, verbose=False, print_freq=10):
    criterion = nn.MSELoss()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.train().to(device)

    for epoch in range(num_epochs):
        total_loss = 0
        total_reconstruction_loss = 0
        total_sparsity_loss = 0
        for x in data_loader:
            x = x[0]
            x = x.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            reconstruction_loss = criterion(outputs, x)
            sparsity_loss =  torch.linalg.norm(model.encode(x), ord=1)
            loss = reconstruction_loss + (lambd *sparsity_loss)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_reconstruction_loss += reconstruction_loss.item()
            total_sparsity_loss += sparsity_loss.item()
        if verbose and epoch % print_freq == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(data_loader):.4f}, Reconstruction Loss: {total_reconstruction_loss/len(data_loader):.4f}, Sparsity Loss: {total_sparsity_loss/len(data_loader):.4f}')