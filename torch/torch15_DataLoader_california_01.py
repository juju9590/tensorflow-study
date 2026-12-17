# torch14_00 copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import random

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score


# import warnings
# warnings.filterwarnings("ignore")  #경고메시지 무시

####### 랜덤 고정 #######
SEED = 33333
random.seed(SEED) #python 고정
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
########################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device :',DEVICE )

#1. 데이터
datasets = fetch_california_housing()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, shuffle=True, random_state= 1235,
    # stratify=y,
)

# print(x_train.shape, y_train.shape) #(16512, 8) (16512,)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 넘파이를 토치텐서로 변환
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

######## torch 데이터셋 만들기 (대표형식) ########
from torch.utils.data import TensorDataset # x, y 합치기
from torch.utils.data import DataLoader    #batch 정의 

####### 1. x, y 합치기 (TensorDataset)
train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)

print(len(train_set)) #16512

####### 2. batch를 정의한다 (DataLoader)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

print(len(train_loader)) #516

#2. 모델구성
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.liner1 = nn.Linear(input_dim, 512)
        self.liner2 = nn.Linear(512, 256)
        self.liner3 = nn.Linear(256, 128)
        self.liner4 = nn.Linear(128, 64)
        self.liner5 = nn.Linear(64, 32)
        self.liner6 = nn.Linear(32, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        print('=======================')

    def forward(self, x):
        x = self.liner1(x)
        x = self.relu(x)
        x = self.liner2(x)
        x = self.liner3(x)
        x = self.relu(x)
        x = self.liner4(x)
        x = self.relu(x)
        x = self.liner5(x)
        x = self.liner6(x)
        return x

model = Model(8, 1).to(DEVICE)

#3. 컴파일, 훈련
# criterion = nn.BCELoss() 
criterion = nn.MSELoss() 
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, loader):
    model.train()

    total_loss = 0

    for x_batch, y_batch in loader:

        optimizer.zero_grad()

        # 순전파 
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        # 역전파
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
            
    return total_loss/len(loader)

epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    print('epoch:{}, loss:{}'.format(epoch, loss)) 

# 4. 평가, 예측
def evaluate(model, criterion, loader):
    model.eval()
    total_loss = 0

    y_predict = []
    y_test2 = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_test2.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)
    y_test2 = torch.cat(y_test2, dim=0)

    return total_loss/len(loader), y_predict, y_test2

last_loss, y_predict, y_test2  = evaluate(model, criterion, test_loader)
print('최종 loss :', last_loss)

print(y_predict[0])
print(y_test2[0])

y_predict = np.round(y_predict.detach().cpu().numpy())
y_test = y_test2.detach().cpu().numpy()

R2 = r2_score(y_test, y_predict)
print('R2 :', R2)

# epoch:100, loss:0.2172504451934450
# 최종 loss : 0.27995841557434364
# tensor([0.6518], device='cuda:0')
# tensor([0.6690], device='cuda:0')
# R2 : 0.7420170307159424

# epoch:100, loss:0.7111591696739197
# 최종 Train loss : 0.7111591696739197
# 최종 Test loss : 0.7026466131210327
# R2 : 0.4549109935760498

