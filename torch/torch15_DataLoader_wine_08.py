# torch14_00 copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import random

from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_wine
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

####### GPU 환경설정 #######
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device :',DEVICE )

#1. 데이터
datasets = load_wine()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, shuffle=True, random_state= 33569,
    stratify=y,
)

print(x_train.shape, y_train.shape) #(142, 13) (142,)
print(np.unique(y_train)) #[0 1 2] 클래스 3개

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 넘파이를 토치텐서로 변환
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

######## torch 데이터셋 만들기 (대표형식) ########
from torch.utils.data import TensorDataset # x, y 합치기
from torch.utils.data import DataLoader    #batch 정의 

####### 1. x, y 합치기 (TensorDataset)
train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)

print(len(train_set)) #142


####### 2. batch를 정의한다 (DataLoader)
train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

print(len(train_loader)) #9

#2. 모델구성
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.liner1 = nn.Linear(input_dim, 64)
        self.liner2 = nn.Linear(64, 32)
        self.liner3 = nn.Linear(32, 64)
        self.liner4 = nn.Linear(64, 64)
        self.liner5 = nn.Linear(64, 32)
        self.liner6 = nn.Linear(32, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.softmax = nn.Softmax()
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
        # x = self.softmax(x)
        return (x)

model = Model(13, 3).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss() 
# criterion = nn.MSELoss() #회귀용
# criterion = nn.BCELoss() #이진분류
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

epochs = 250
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


y_predict = torch.argmax(y_predict, dim=1)
y_predict =y_predict.detach().cpu().numpy()
y_test = y_test2.detach().cpu().numpy()

acc = accuracy_score(y_test, y_predict)
print('acc :', acc)


# epoch:250, loss:0.0037322058342397213
# 최종 loss : 0.0625913824721162
# acc : 0.9722222222222222



