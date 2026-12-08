# keras 22 copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

# pip install scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 0. GPU 사용 환경 설정
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

#1. 데이터
# WSL에서 Windows C 드라이브 접근
path = '/mnt/c/study/_data/kaggle_santander/'

train_csv = pd.read_csv(path + "train.csv", index_col=0) #파일이 있는 경로 표시
test_csv = pd.read_csv(path + "test.csv", index_col=0)
submission_csv = pd.read_csv(path + "sample_submission.csv", index_col=0)

# print(train_csv.shape) #(200000, 201)
# print(test_csv.shape) #(200000, 200)
# print(submission_csv.shape) #(200000, 1)

x = train_csv.drop(['target'], axis=1) 
y = train_csv['target']

x = np.array(x)
y = np.array(y)
# torch에서는 판다스나 시리즈 데이터를 못읽어. 그래서 넘파이로 변환 필요
# np.array 또는 .to_numpy() 처리 필요

print(x.shape, y.shape) #(200000, 200) (200000,)
print(np.unique(y, return_counts=True)) #(array([0, 1]), array([179902,  20098]))

x_train, x_test, y_train, y_test = train_test_split(x, y,
                 train_size=0.7,
                 random_state=345,
                 stratify=y,
                 )

print(x_train.shape, y_train.shape) #(140000, 200) (140000,)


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
# torch.float32
# torch.Size([140000, 200]) torch.Size([140000, 1])
# torch.Size([60000, 200]) torch.Size([60000, 1])
# <class 'torch.Tensor'>

#2. 모델구성
model = nn.Sequential(
    nn.Linear(200, 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.SiLU(),
    nn.Linear(64, 32),
    nn.Linear(32, 1),
    nn.Sigmoid(),
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.BCELoss() 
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
y_pred = np.round(y_pred)
y_test = y_test.detach().cpu().numpy() # 넘파이로 변환
acc = accuracy_score(y_test, y_pred)
print('acc :', acc)

# 최종 Train loss : 0.1548827886581421
# 최종 Test loss : 0.3197588622570038
# acc : 0.8927




