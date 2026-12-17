# 10-1  copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import random

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error

####### 랜덤 고정 #######
SEED = 33333
random.seed(SEED) #python 고정
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
########################

# 0. GPU 사용 환경 설정
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device :',DEVICE )

#1. 데이터
datasets = fetch_california_housing() 
x = datasets.data
y = datasets.target

print(x.shape, y.shape) #(20640, 8) (20640,)

x_train, x_test, y_train, y_test = train_test_split(
# 데이터의 순서는 바뀌면 안된다.
    x,y,
    train_size=0.8,
    # test_size=0.2,
    # shuffle=True, #디폴트 섞는다
    random_state=777,
) 

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Torch 형식으로 변환
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

# print("====================================================")
# print(x_train.dtype)
# print(x_train.shape, y_train.shape)
# print(x_test.size(), y_test.size())
# print(type(x_train))
# print("====================================================")

# exit()

# torch.float32
# torch.Size([16512, 8]) torch.Size([16512, 1])
# torch.Size([4128, 8]) torch.Size([4128, 1])
# <class 'torch.Tensor'>

#2. 모델구성
# model = nn.Sequential(
#     nn.Linear(8, 512),
#     nn.ReLU(),
#     nn.Linear(512, 256),
#     nn.Linear(256, 128),
#     nn.ReLU(),
#     nn.Linear(128, 64),
#     nn.SiLU(),
#     nn.Linear(64, 32),
#     nn.Linear(32, 1),
# ).to(DEVICE)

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

def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()

    # 순전파 
    hypothesis = model(x)
    loss = criterion(hypothesis, y)

    # 역전파
    loss.backward()
    optimizer.step()
        
    return loss.item() 

epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print('epoch:{}, loss:{}'.format(epoch, loss)) 

# 4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y)

    return loss2.item()

loss2 = evaluate(model, criterion, x_test, y_test)

print('최종 Train loss :', loss)
print('최종 Test loss :', loss2)

# 예측
y_pred = model(x_test)
y_pred = y_pred.detach().cpu().numpy()
# y_pred = np.round(y_pred)
y_test = y_test.detach().cpu().numpy() # 넘파이로 변환
R2 = r2_score(y_test, y_pred)
print('R2 :', R2)

# epoch:100, loss:0.7111591696739197
# 최종 Train loss : 0.7111591696739197
# 최종 Test loss : 0.7026466131210327
# R2 : 0.4549109935760498

