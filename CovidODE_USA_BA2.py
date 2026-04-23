from torchdiffeq import odeint
# from torchdiffeq import odeint_adjoint as odeint
# from scipy.integrate import odeint
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from datetime import datetime
import torch
from torch import tensor
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from torch.autograd import Variable
from scipy.optimize import curve_fit
import torch.nn.functional as F
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import time
start_time = time.time()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# device = torch.device("cpu")
def setupSeed(n):
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)
    torch.backends.cudnn.deterministic = True
setupSeed(-23333)

po = pd.read_csv("USA_Covid.csv")
po = po.iloc[40:85, :]
l = len(po)
df = po
x = po['Day']
t = np.linspace(0, l - 1, l)

df = df.iloc[:, [16]]
print(df)
t1 = range(l)
timeseries = np.array(list(zip(df['Omicron(BA.2)'], t1)))
timeseries = timeseries[~np.isnan(timeseries).any(axis=1)]
timeseries = timeseries.astype('float32')
train_size = int(len(timeseries) * 0.8)
test_size = len(timeseries) - train_size
train, test = timeseries[:train_size], timeseries[train_size:]
t_t = torch.tensor(t.astype('float32')).to(device)

def create_dataset(X, y):
    """Transform a time series into a prediction dataset
    """
    # X, y = [], []
    return torch.tensor(X).view(-1, 1).requires_grad_(True).to(device), torch.tensor(y).view(-1, 1).requires_grad_(True).to(device)

X_train, y_train = create_dataset(train[:, 1], train[:, 0])
X_test, y_test = create_dataset(test[:, 1], test[:, 0])
X, y = create_dataset(timeseries[:, 1], timeseries[:, 0])

t_train = torch.tensor(np.linspace(0, train_size - 1, train_size).astype('float32')).to(device)
t_test = torch.tensor(np.linspace(train_size, l - 1, test_size).astype('float32')).to(device)

N = 1.0
n = 333.3e6 
initial = 1000
y2_0 = torch.tensor([0.00001, 0.85]).to(device)
count = 0

def gradient(y, t, order = 1):
    if order == 1:
        return torch.autograd.grad(y, t, grad_outputs=torch.ones_like(y), create_graph=True, only_inputs=True)[0]
    else:
        return gradient(gradient(y, t), t, order = order - 1)
    
class Model(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.linear1 = nn.Linear(features, 16)
        self.linear2 = nn.Linear(16, 64)
        self.linear3 = nn.Linear(64, 64)
        self.linear4 = nn.Linear(64, 128)
        self.linear5 = nn.Linear(128, 128)
        self.linear6 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(p=0.5)
    def forward(self, x):
        x = x.float().requires_grad_(True)
        x = self.linear1(x)
        x = nn.functional.relu(x)
        x = self.linear2(x)
        x = nn.functional.relu(x)
        x = self.linear3(x)
        x = nn.functional.relu(x)
        x = self.linear6(x)
        return x 
    
def NODE(y2_0, y):

    model = Model(features=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    loss_fn = nn.MSELoss(reduction='mean').to(device)

    def model3(t, y3):

        [I, B] = y3

        [beta] = F.softplus(torch.reshape(model(t.view(-1, 1)), (-1, )).requires_grad_(True).to(device))

        gamma = 0.85
        q = 0.001
        CU = 10
        CA = 1
        ro = 0.8

        L = torch.reshape(beta * (1 - I) * I * (B + q * (1 - B))**2, (-1, )).requires_grad_(True).to(device)
        dIdt = L - gamma * I
        dBdt = torch.reshape(ro * CU * B * (1 - B) * (CA / CU - I * N), (-1, )).requires_grad_(True).to(device)

        dy3dt = torch.stack((dIdt, dBdt), 1).requires_grad_(True).view(-1).to(device)

        return dy3dt

    n_epochs1 = 8000
    for epoch in range(n_epochs1):

        y_pred = odeint(model3, y2_0, t_t, method='euler')       

        y_pred = (y_pred[:, 0] * n).view(-1, 1).requires_grad_(True).to(device)

        loss = loss_fn(y_pred, y) 
        if epoch % 100 == 0:
            print(loss)

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()
        # Validation
        if epoch % 100 != 0:
            continue
        with torch.no_grad():
            train_rmse = np.sqrt(loss.cpu())
            y_pred1 = odeint(model3, y2_0, t_test, method='euler')[:, 0].view(-1, 1).to(device)
            loss1 = loss_fn(y_pred1 * n, y_test)
            test_rmse = np.sqrt(loss1.cpu())
        print("Epoch %d: train RMSE %.4f, test RMSE %.4f" % (epoch, train_rmse, test_rmse))
    
    return model

mo = NODE(y2_0, y)
noise_level = 0.1
noise = torch.randn_like(y) * noise_level * torch.std(y)
y_noisy = (y + noise).detach()  
mo_noisy = NODE(y2_0, y_noisy)

def modelFinal3(t, y3):

    [I, B] = y3

    [beta] = F.softplus(torch.reshape(mo(t.view(-1, 1)), (-1, 1)).requires_grad_(True).to(device))

    gamma = 0.85
    q = 0.001
    CU = 10
    CA = 1
    ro = 0.8

    L = torch.reshape(beta * (1 - I) * I * (B + q * (1 - B))**2, (-1, )).requires_grad_(True).to(device)
    dIdt = L - gamma * I
    dBdt = torch.reshape(ro * CU * B * (1 - B) * (CA / CU - I * N), (-1, )).requires_grad_(True).to(device)

    dy3dt = torch.stack((dIdt, dBdt), 1).requires_grad_(True).view(-1).to(device)
    return dy3dt

def modelFinal3_noisy(t, y3):

    [I, B] = y3

    [beta] = F.softplus(torch.reshape(mo_noisy(t.view(-1, 1)), (-1, 1)).requires_grad_(True).to(device))

    gamma = 0.85
    q = 0.001
    CU = 10
    CA = 1
    ro = 0.8

    L = torch.reshape(beta * (1 - I) * I * (B + q * (1 - B))**2, (-1, )).requires_grad_(True).to(device)
    dIdt = L - gamma * I
    dBdt = torch.reshape(ro * CU * B * (1 - B) * (CA / CU - I * N), (-1, )).requires_grad_(True).to(device)

    dy3dt = torch.stack((dIdt, dBdt), 1).requires_grad_(True).view(-1).to(device)
    return dy3dt

yFinal = (odeint(modelFinal3, y2_0, t_t, method='euler')[:, 0]).cpu().detach().numpy()
yFinal = torch.tensor(yFinal)
yFinal_noisy = (odeint(modelFinal3_noisy, y2_0, t_t, method='euler')[:, 0]).cpu().detach().numpy()
yFinal_noisy = torch.tensor(yFinal_noisy)

print(yFinal)
print(yFinal_noisy)

font = {'family':'Times New Roman'  #'serif', 
#         ,'style':'italic'
        ,'weight':'normal'  # 'bond' 
#         ,'color':'red'
        ,'size':18
       }

font1 = {'family' : 'Times New Roman',
'weight' : 'normal',
'size'   : 18,
}

from torcheval.metrics import R2Score
metric = R2Score()
metric.update(yFinal[1:] * n, y[1:].reshape(-1).cpu().detach())
print(metric.compute())

from scipy import stats
res = yFinal[2:] * n - y[2:].reshape(-1).cpu().detach()
v = torch.var(res)
SSR = torch.sum(torch.square(res))
s = torch.tensor(l - 2)
lnLi = - s / 2 * torch.log(2 * torch.pi * v) - 1 / (2 * v) * SSR
BIC = 8 * torch.log(s) - 2 * lnLi
print(BIC)

# plt.figure(figsize=(10, 6))
plt.scatter(t[5:], y[5:].cpu().detach().numpy(), color='#99b9e9', s=60, label='Real data in USA', zorder=5)
plt.scatter(t[5:], y_noisy[5:].cpu().detach().numpy(), color='gray', marker='x', s=50, alpha=0.7, label='Noisy data (+10%)', zorder=4)
plt.plot(t[5:], yFinal[5:] * n, color='#e3716e', linewidth=2.5, label='Baseline prediction in USA')
plt.plot(t[5:], yFinal_noisy[5:] * n, color='green', linewidth=2.5, linestyle='--', alpha=0.8, label='Prediction on noisy data')
plt.legend(loc='best', prop=font)
plt.xlabel('t', fontdict=font)
plt.ylabel('I', fontdict=font, rotation=0)
xData = [5, 16, 24, 32, 40]
xLim= ["2021-09","2022-05","2022-09", "2023-01", "2023-04"]
plt.xticks(xData,xLim)
plt.show()

t_tensor = torch.tensor(t, dtype=torch.float32).view(-1, 1).to(device)
Beta_pred = F.softplus(mo(t_tensor))
Beta_plot = Beta_pred.detach().cpu().numpy()
Beta_plot = np.squeeze(Beta_plot)
print(Beta_plot)
plt.plot(t[5:], Beta_plot[5:],  color='#e3716e', label=r'Predicted $\beta(t)$ in USA')
plt.xlabel('t', fontdict=font)
plt.ylabel('Learned\n' + r'$\beta(t)$', fontdict=font, rotation=0, labelpad=5, ha='right', va='center')
xData = [5, 16, 24, 32, 40]
xLim= ["2021-09","2022-05","2022-09", "2023-01", "2023-04"]
plt.xticks(xData,xLim)

# plt.savefig('USA2_beta.eps', dpi=600, format='eps')
# plt.savefig('USA2_beta.svg', dpi=600, format='svg')
plt.show()
