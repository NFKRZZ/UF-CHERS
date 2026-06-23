# -*- coding: utf-8 -*-
"""
Created on Fri Nov 29 10:30:49 2024
@author: bgeiger3
"""

#run "pip install torch" to install pytorch
import torch
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as matplotlib
matplotlib.rcParams.update({'figure.max_open_warning':False})
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "dejavuserif"
matplotlib.rcParams.update({'font.size': 18})
plt.close('all')

import os

# Set an environment variable
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# -----------------------------------------------------------------------------
# ----------------------- Define general settings -----------------------------
# -----------------------------------------------------------------------------
n_points=8
n_samples=200000

## the neutral network we define has two layers. Define the size of these layers
hiddensize_1 = 80
hiddensize_2 = 60
hiddensize_3 = 30

## define output size of neutral network (the width and pos of a gaussian)
outputsize=2

## neutral network traning 
num_epochs = 300 # number of times the entire training set is examined
batch_size = 64 # number of samples the neural net analyzes at a time, and performs backpropagation after each batch
learning_rate = 2e-6 # the distance traveled by the optmizer to find the local minimum



# -----------------------------------------------------------------------------
# ----------------------- generate synthetic spectra --------------------------
# -----------------------------------------------------------------------------
## define wavelengths array for spectra
wavel = np.linspace(527.9,529.8, n_points, dtype=float)

## generate a set of gaussian curves with a well defined width
width = np.zeros(n_samples)
pos=np.zeros(n_samples)
data=np.zeros((n_samples,n_points))
for i in range(n_samples):
    ampl = 1.
    pos[i] = np.random.uniform(528.9,529.3)
    width[i] = np.random.uniform(0.01, 0.4) #define range of widths
    data[i,:] = ampl*np.exp(-(wavel-pos[i])**2/(2*(width[i]**2)))

#add noise to the training data to model experimental data
count_to_photon_conversion=1.e3
readoutnoise=10.
sigma=np.zeros((n_samples,n_points))
for i in range(n_samples):
    sigma[i,:]=np.sqrt(data[i,:]*count_to_photon_conversion+readoutnoise**2)/count_to_photon_conversion
    data[i,:]+=np.random.randn(n_points)*sigma[i,:]
    

## plot data
plt.figure()
wavel2=np.linspace(527.9,529.8, 100, dtype=float)
for i in range(20):
    plt.plot(wavel2,ampl*np.exp(-(wavel2-pos[i])**2/(2*(width[i]**2))))
    plt.errorbar(wavel, data[i,:],sigma[i,:],linestyle=' ', marker='o', capsize=5, capthick=1, ecolor='black')
plt.grid()
plt.title("Training Data")
plt.xlabel('Wavelength [nm]')
plt.ylabel('Intensity [a.u.]')
plt.tight_layout()
plt.show()
## ----------------------------------------------------------------------------
## -------------------Prepare data for the neutral network --------------------
## ----------------------------------------------------------------------------
# define torch tensors
input_tensor = torch.tensor(data, dtype = torch.float)
y_values=np.zeros((n_samples,2))
y_values[:,0]=width
y_values[:,1]=pos
y_values = torch.tensor((y_values), dtype = torch.float)
#y_values = y_values.reshape(n_samples,1)

# split the data into validation and training data
from sklearn.model_selection import train_test_split
train_input, val_input, train_target, val_target = train_test_split(input_tensor, y_values,
test_size = 0.2, random_state = 42)

## define differet datasets for the training and validation data with a given batch size
class MyDataset():    
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def __len__(self):
        return len(self.x)
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]  
    
#Data is shuffled to ensure that the nn isn't memorizing the order of data
train_data = torch.utils.data.DataLoader(MyDataset(train_input, train_target), batch_size = batch_size, shuffle = True)
val_data   = torch.utils.data.DataLoader(MyDataset(val_input, val_target), batch_size = batch_size, shuffle = False)


# -----------------------------------------------------------------------------
# --------------- Prepare the neutral network and optimizer -------------------
# -----------------------------------------------------------------------------
class NeuralNetwork(torch.nn.Module):
    def __init__(self, n_points, hiddensize_1, hiddensize_2, hiddensize_3, outputsize):
        super(NeuralNetwork, self).__init__()
        # performs a linear transformation that allows the input of size "n_points" and output of size
        "hiddensize"
        self.fc1 = torch.nn.Linear(n_points, hiddensize_1) #performs a linear transformation that allows the input of size "num_points" and output of size "hiddensize"
        self.fc2 = torch.nn.Linear(hiddensize_1, hiddensize_2)
        self.fc3 = torch.nn.Linear(hiddensize_2, hiddensize_3)
        self.fc4 = torch.nn.Linear(hiddensize_3, outputsize)
        self.relu = torch.nn.ReLU() # squishing function
        
    def forward(self, x): # define forward propagation
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        out = self.relu(out)
        out = self.fc4(out)
        return out

def train(NeuralNetwork, criterion, optimizer, train_dataloader, val_dataloader, num_epochs):
    training_loss =   np.zeros(num_epochs)
    validation_loss = np.zeros(num_epochs)
    for epoch in range(num_epochs):
        if epoch % 10==0:
            print(epoch)
            
        ## Train
        NeuralNetwork.train() #Set the model to training mode
        train_loss = 0.0 #initialize loss to be zero
        for data in train_dataloader:
            inputs, labels = data
            optimizer.zero_grad()
            outputs = NeuralNetwork(inputs)
            loss = criterion(outputs.float(), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        training_loss[epoch] = train_loss / len(train_dataloader) #calculate average training loss
        
        ## Validate
        NeuralNetwork.eval() # Set the model to evaluation mode
        val_loss = 0.0
        with torch.no_grad():
            for data in val_dataloader:
                inputs, labels = data
                outputs = NeuralNetwork(inputs)
                loss = criterion(outputs.float(), labels) #calculates loss between prediction and target
                val_loss += loss.item() #sums up loss per each item
        validation_loss[epoch] =  val_loss / len(val_dataloader)
    return(training_loss, validation_loss)

# define the neutral network
neurnet = NeuralNetwork(n_points, hiddensize_1, hiddensize_2, hiddensize_3, outputsize) # define another variable to avoid calling class directly
# define the Loss function
criterion = torch.nn.MSELoss()
# define the optimizer
# use Adam optimizer and larger learning rate for faster model convergence
optimizer = torch.optim.Adam(neurnet.parameters(), lr=learning_rate)


# -----------------------------------------------------------------------------
# --------------- Run the neutral network training algorithm ------------------
# -----------------------------------------------------------------------------
print('start training')
training_loss, validation_loss = train(neurnet, criterion, optimizer, train_data, val_data, num_epochs)



# -----------------------------------------------------------------------------
# ---------------------- Plot and analyzer results ----------------------------
# -----------------------------------------------------------------------------
plt.figure()
plt.semilogy(training_loss, label = 'Training Loss')
plt.plot(validation_loss, label = 'Validation Loss')
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
#plt.ylim(bottom=0)
plt.legend(fontsize=12)
plt.tight_layout()
plt.grid(True)
plt.savefig('loss_curve.png')



test_outputs = neurnet(torch.tensor(val_input, dtype = torch.float))
y_pred=test_outputs.detach().numpy()
val_target=val_target.detach().numpy()

plt.figure()
plt.plot(y_pred[:,0],label='neural network prediction')
plt.plot(val_target[:,0],label='ground truth')
plt.xlabel('test data set #')
plt.ylabel('gaussian width [nm]')
plt.legend(fontsize=12)

plt.figure()
plt.plot(y_pred[:,1],label='neural network prediction')
plt.plot(val_target[:,1],label='ground truth')
plt.xlabel('test data set #')
plt.ylabel('gaussian position [nm]')
plt.legend(fontsize=12)

def calculate_r2(y_true, y_pred):
    """
    Calculate the R-squared value (coefficient of determination).
    
    Parameters:
        y_true (array-like): The true values.
        y_pred (array-like): The predicted values.
    
    Returns:
        float: The R-squared value.
    """
    
    # Calculate total sum of squares (TSS) and residual sum of squares (RSS)
    tss = np.sum((y_true - np.mean(y_true)) ** 2)
    rss = np.sum((y_true - y_pred) ** 2)
    
    # Compute R-squared
    r2 = 1 - (rss / tss)
    return r2


r2=calculate_r2(val_target[:,0], y_pred[:,0])
print('R2=',r2)
r2=calculate_r2(val_target[:,1], y_pred[:,1])
print('R2=',r2)
plt.title('R2 value = '+str(np.round(r2,3)))
plt.tight_layout()
plt.grid(True)
plt.savefig('gaussian_nn_fit.png')

# add scatter plot showing predited widths vs true widths to evaluate model performance
plt.figure()
plt.scatter(val_target[:,0], y_pred[:,0], alpha=0.5)
plt.plot([0,0.4],[0,0.4],'r--') # identity line for reference
plt.xlabel('True Width')
plt.ylabel('Predicted Width')
plt.title(f'R² = {r2:.3f}')
plt.grid(True)
plt.tight_layout()
plt.savefig('pred_vs_true.png')



# add scatter plot showing predited widths vs true widths to evaluate model performance
plt.figure()
plt.scatter(val_target[:,1], y_pred[:,1], alpha=0.5)
plt.plot([528.9,529.3],[528.9,529.3],'r--') # identity line for reference
plt.xlabel('True Pos')
plt.ylabel('Predicted Pos')
plt.title(f'R² = {r2:.3f}')
plt.grid(True)
plt.tight_layout()
plt.savefig('pred_vs_true.png')
# ------------------------------------------------------------------------------------------------------------------
#save the neural network
#torch.save(neurnet.state_dict(),'model_params_1.pth')

