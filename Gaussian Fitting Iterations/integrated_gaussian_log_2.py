# -*- coding: utf-8 -*-
"""
Created on Fri Nov 29 10:30:49 2024
@author: bgeiger3
"""

#run "pip install torch" to install pytorch
import torch
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf
import matplotlib as matplotlib
matplotlib.rcParams.update({'figure.max_open_warning':False})
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "dejavuserif"
matplotlib.rcParams.update({'font.size': 18})
plt.close('all')

import os
import time

# Set an environment variable
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# -----------------------------------------------------------------------------
# ----------------------- Define general settings -----------------------------
# -----------------------------------------------------------------------------
n_points=8
n_samples=200000

## the neutral network we define has two layers. Define the size of these layers
hiddensize_1 = 128
hiddensize_2 = 96
hiddensize_3 = 64

## define output size of neural network (integrated area, width, and pos of a gaussian)
outputsize=3

## neutral network traning 
num_epochs = 300 # number of times the entire training set is examined
batch_size = 64 # number of samples the neural net analyzes at a time, and performs backpropagation after each batch
learning_rate = 5e-5 # the distance traveled by the optmizer to find the local minimum
weight_decay = 1e-4 # small regularization term for AdamW
add_noise = True



# -----------------------------------------------------------------------------
# ----------------------- generate synthetic spectra --------------------------
# -----------------------------------------------------------------------------
## define wavelength bins for spectra
first_channel_center = 527.9 #nm
channel_width = 0.25 #nm
wavel = first_channel_center + channel_width * np.arange(n_points, dtype=float)
bin_edges = np.zeros(n_points + 1, dtype=float)
bin_edges[:-1] = wavel - 0.5 * channel_width
bin_edges[-1] = wavel[-1] + 0.5 * channel_width
bin_widths = np.diff(bin_edges)
wavel_min = bin_edges[0]
wavel_max = bin_edges[-1]

def gaussian_bin_integral(bin_edges, area, center, width):
    """
    Integrate a normalized Gaussian over each spectrometer wavelength bin.
    The area parameter is the total area under the continuous Gaussian.
    """
    lo = bin_edges[:-1]
    hi = bin_edges[1:]
    z_lo = (lo - center) / (np.sqrt(2.0) * width)
    z_hi = (hi - center) / (np.sqrt(2.0) * width)
    return 0.5 * area * (erf(z_hi) - erf(z_lo))

## generate a set of gaussian curves with a well defined width
area = np.zeros(n_samples)
width = np.zeros(n_samples)
pos=np.zeros(n_samples)
data=np.zeros((n_samples,n_points))
for i in range(n_samples):
    area[i] = np.random.uniform(0.05, 1.0)
    pos[i] = np.random.uniform(528.9,529.3)
    width[i] = np.random.uniform(0.01, 0.4) #define range of widths
    data[i,:] = gaussian_bin_integral(bin_edges, area[i], pos[i], width[i])

#add noise to the training data to model experimental data
count_to_photon_conversion=1.e3
readoutnoise=10.
sigma=np.zeros((n_samples,n_points))
if add_noise:
    for i in range(n_samples):
        sigma[i,:]=np.sqrt(data[i,:]*count_to_photon_conversion+readoutnoise**2)/count_to_photon_conversion
        data[i,:]+=np.random.randn(n_points)*sigma[i,:]
    

## plot data
plt.figure()
wavel2=np.linspace(wavel_min,wavel_max, 100, dtype=float)
for i in range(20):
    continuous_gaussian = area[i] / (np.sqrt(2.0 * np.pi) * width[i]) * np.exp(-(wavel2-pos[i])**2/(2*(width[i]**2)))
    plt.plot(wavel2, continuous_gaussian)
    # The NN input is data[i, :] as integrated bin area. Divide by bin width here
    # only so the binned values can be compared with the continuous density curve.
    plt.errorbar(wavel, data[i,:] / bin_widths, sigma[i,:] / bin_widths, linestyle=' ', marker='o', capsize=5, capthick=1, ecolor='black')
plt.grid()
plt.title("Training Data: Continuous Density and Binned Averages")
plt.xlabel('Wavelength [nm]')
plt.ylabel('Average bin intensity [a.u./nm]')
plt.tight_layout()
plt.show()
## ----------------------------------------------------------------------------
## -------------------Prepare data for the neutral network --------------------
## ----------------------------------------------------------------------------
# define raw training targets: integrated area, log(sigma), center
y_values=np.zeros((n_samples,3))
y_values[:,0]=area
y_values[:,1]=np.log(width)
y_values[:,2]=pos

# split the data into validation and training data
from sklearn.model_selection import train_test_split
train_input_raw, val_input_raw, train_target_raw, val_target_raw = train_test_split(
    data, y_values, test_size = 0.2, random_state = 42
)

# Normalize inputs and targets using training-set statistics only.
# The model trains on normalized values, then predictions are converted back below.
input_mean = train_input_raw.mean(axis=0, keepdims=True)
input_std = train_input_raw.std(axis=0, keepdims=True)
input_std[input_std < 1e-12] = 1.0

target_mean = train_target_raw.mean(axis=0, keepdims=True)
target_std = train_target_raw.std(axis=0, keepdims=True)
target_std[target_std < 1e-12] = 1.0

train_input = torch.tensor((train_input_raw - input_mean) / input_std, dtype = torch.float)
val_input = torch.tensor((val_input_raw - input_mean) / input_std, dtype = torch.float)
train_target = torch.tensor((train_target_raw - target_mean) / target_std, dtype = torch.float)
val_target = torch.tensor((val_target_raw - target_mean) / target_std, dtype = torch.float)

print('input mean=', input_mean)
print('input std=', input_std)
print('target mean [area, log_width, pos]=', target_mean)
print('target std [area, log_width, pos]=', target_std)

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

def train(NeuralNetwork, criterion, optimizer, train_dataloader, val_dataloader, num_epochs, scheduler=None):
    training_loss =   np.zeros(num_epochs)
    validation_loss = np.zeros(num_epochs)
    for epoch in range(num_epochs):
        if epoch % 10==0:
            print(epoch, 'lr=', optimizer.param_groups[0]['lr'])
            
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
        if scheduler is not None:
            scheduler.step(validation_loss[epoch])
    return(training_loss, validation_loss)

# define the neutral network
neurnet = NeuralNetwork(n_points, hiddensize_1, hiddensize_2, hiddensize_3, outputsize) # define another variable to avoid calling class directly
# define the Loss function
# SmoothL1/Huber is quadratic near zero like MSE, but less dominated by large
# noisy outliers. The targets are normalized, so beta=0.5 means errors below
# about half a target standard deviation get the stronger quadratic penalty.
criterion = torch.nn.SmoothL1Loss(beta=0.5)
# define the optimizer
# AdamW is Adam with better-behaved weight decay regularization.
optimizer = torch.optim.AdamW(neurnet.parameters(), lr=learning_rate, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=15, min_lr=1e-6
)


# -----------------------------------------------------------------------------
# --------------- Run the neutral network training algorithm ------------------
# -----------------------------------------------------------------------------
print('start training')
training_start_time = time.time()
training_loss, validation_loss = train(neurnet, criterion, optimizer, train_data, val_data, num_epochs, scheduler)
training_elapsed = time.time() - training_start_time
print(f'training completed in {training_elapsed:.2f} seconds ({training_elapsed / 60:.2f} minutes)')



# -----------------------------------------------------------------------------
# ---------------------- Plot and analyzer results ----------------------------
# -----------------------------------------------------------------------------
plt.figure()
plt.semilogy(training_loss, label = 'Training Loss')
plt.plot(validation_loss, label = 'Validation Loss')
plt.xlabel("Epoch")
plt.ylabel("SmoothL1 Loss")
#plt.ylim(bottom=0)
plt.legend(fontsize=12)
plt.tight_layout()
plt.grid(True)
plt.savefig('loss_curve.png')



test_outputs = neurnet(val_input)
y_pred_norm=test_outputs.detach().numpy()
val_target_norm=val_target.detach().numpy()
y_pred_training_units = y_pred_norm * target_std + target_mean
val_target_training_units = val_target_norm * target_std + target_mean
y_pred = np.zeros_like(y_pred_training_units)
val_target = np.zeros_like(val_target_training_units)
y_pred[:,0] = y_pred_training_units[:,0]
y_pred[:,1] = np.exp(y_pred_training_units[:,1])
y_pred[:,2] = y_pred_training_units[:,2]
val_target[:,0] = val_target_training_units[:,0]
val_target[:,1] = np.exp(val_target_training_units[:,1])
val_target[:,2] = val_target_training_units[:,2]

plt.figure()
plt.plot(y_pred[:,0],label='neural network prediction')
plt.plot(val_target[:,0],label='ground truth')
plt.xlabel('test data set #')
plt.ylabel('gaussian integrated area [a.u.]')
plt.legend(fontsize=12)

plt.figure()
plt.plot(y_pred[:,1],label='neural network prediction')
plt.plot(val_target[:,1],label='ground truth')
plt.xlabel('test data set #')
plt.ylabel('gaussian width [nm]')
plt.legend(fontsize=12)

plt.figure()
plt.plot(y_pred[:,2],label='neural network prediction')
plt.plot(val_target[:,2],label='ground truth')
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


r2_area=calculate_r2(val_target[:,0], y_pred[:,0])
print('Area R2=',r2_area)
r2_log_width=calculate_r2(val_target_training_units[:,1], y_pred_training_units[:,1])
print('Log Width R2=',r2_log_width)
r2_width=calculate_r2(val_target[:,1], y_pred[:,1])
print('Width R2=',r2_width)
r2_pos=calculate_r2(val_target[:,2], y_pred[:,2])
print('Position R2=',r2_pos)
plt.title('R2 value = '+str(np.round(r2_pos,3)))
plt.tight_layout()
plt.grid(True)
plt.savefig('gaussian_nn_fit.png')

# add scatter plot showing predicted areas vs true areas to evaluate model performance
plt.figure()
plt.scatter(val_target[:,0], y_pred[:,0], alpha=0.5)
plt.plot([0.05,1.0],[0.05,1.0],'r--') # identity line for reference
plt.xlabel('True Area')
plt.ylabel('Predicted Area')
plt.title(f'R² = {r2_area:.3f}')
plt.grid(True)
plt.tight_layout()
plt.savefig('pred_vs_true_area.png')



# add scatter plot showing predited widths vs true widths to evaluate model performance
plt.figure()
plt.scatter(val_target[:,1], y_pred[:,1], alpha=0.5)
plt.plot([0,0.4],[0,0.4],'r--') # identity line for reference
plt.xlabel('True Width')
plt.ylabel('Predicted Width')
plt.title(f'R² = {r2_width:.3f}')
plt.grid(True)
plt.tight_layout()
plt.savefig('pred_vs_true_width.png')



# add scatter plot showing width error vs true width to diagnose narrow-line failures
plt.figure()
plt.scatter(val_target[:,1], y_pred[:,1] - val_target[:,1], alpha=0.5)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('True Width')
plt.ylabel('Predicted Width - True Width')
plt.title('Width Error vs True Width')
plt.grid(True)
plt.tight_layout()
plt.savefig('width_error_vs_true_width.png')



# add scatter plot showing predited positions vs true positions to evaluate model performance
plt.figure()
plt.scatter(val_target[:,2], y_pred[:,2], alpha=0.5)
plt.plot([528.9,529.3],[528.9,529.3],'r--') # identity line for reference
plt.xlabel('True Pos')
plt.ylabel('Predicted Pos')
plt.title(f'R² = {r2_pos:.3f}')
plt.grid(True)
plt.tight_layout()
plt.savefig('pred_vs_true_pos.png')

# ------------------------------------------------------------------------------------------------------------------
#save the neural network
torch.save(neurnet.state_dict(),'model_params_1.pth')

