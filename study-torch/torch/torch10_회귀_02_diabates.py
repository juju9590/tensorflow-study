# keras 28-2 copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error

# 0. GPU 사용 환경 설정
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

#1. 데이터
datasets = load_diabetes() 
x = datasets.data
y = datasets.target

print(x.shape, y.shape) #(442, 10) (442,)

x_train, x_test, y_train, y_test = train_test_split(
# 데이터의 순서는 바뀌면 안된다.
    x,y,
    train_size=0.8,
    # test_size=0.2,
    # shuffle=True, #디폴트 섞는다
    random_state=12356,
) 

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Torch 형식으로 변환
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("====================================================")
print(x_train.dtype)
print(x_train.shape, y_train.shape)
print(x_test.size(), y_test.size())
print(type(x_train))
print("====================================================")

# torch.float32
# torch.Size([353, 10]) torch.Size([353, 1])
# torch.Size([89, 10]) torch.Size([89, 1])
# <class 'torch.Tensor'>

#2. 모델구성
model = nn.Sequential(
    nn.Linear(10, 256),
    nn.ReLU(),
    nn.Linear(256, 64),
    nn.Linear(64, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.SiLU(),
    nn.Linear(64, 32),
    nn.Linear(32, 1),
).to(DEVICE)

#3. 컴파일, 훈련
# criterion = nn.BCELoss() 
criterion = nn.MSELoss() 
optimizer = optim.Adam(model.parameters(), lr=0.01)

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

epochs = 1000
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

# epoch:100, loss:3782.407958984375
# 최종 Train loss : 3782.407958984375
# 최종 Test loss : 3139.6376953125
# R2 : 0.4270285964012146

