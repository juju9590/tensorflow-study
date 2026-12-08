# 9-2 copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# pip install scikit-learn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 0. GPU 사용 환경 설정
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

#1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, 
    train_size=0.7, 
    # test_size=0.3, 
    # shuffle=True, 
    random_state=12345, 
    stratify=y,
)

# print("x_train : ", x_train)
# print("x_test : ", x_test)
# print("y_train : ", y_train)
# print("y_test : ", y_test)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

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
# torch.Size([398, 30]) torch.Size([398, 1])
# torch.Size([171, 30]) torch.Size([171, 1])
# <class 'torch.Tensor'>


#2. 모델구성
model = nn.Sequential(
    nn.Linear(30, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 64),
    nn.SiLU(),
    nn.Linear(64, 16),
    nn.Linear(16, 1),
    nn.Sigmoid(),
).to(DEVICE)

#3. 컴파일, 훈련
# criterion = nn.MSELoss() #회귀
criterion = nn.BCELoss() #바이너리크로스엔트로피 (이진분류)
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
    loss = train(
        model, criterion, optimizer, x_train, y_train
    )
    print('epoch:{}, loss:{}'.format(epoch, loss)) # loss=BCE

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

y_pred = model(x_test)
# print(y_pred.dtype)
# print(type(y_pred))
# print(y_pred[0])

# torch.float32
# <class 'torch.Tensor'>
# tensor([1.], device='cuda:0', grad_fn=<SelectBackward0>)
# (torch215) torch01@DESKTOP-U75TSAL:~/study-torch$ 

y_pred = y_pred.detach().cpu().numpy()
# print(y_pred[:20])
y_pred = np.round(y_pred)
# print(y_pred[:20]) # 넘파이

y_test = y_test.detach().cpu().numpy() # 넘파이로 변환

acc = accuracy_score(y_test, y_pred)
print('acc :', acc)

# epoch:100, loss:1.2035765166729107e-06
# 최종 Train loss : 1.2035765166729107e-06
# 최종 Test loss : 0.21554483473300934
# acc : 0.9707602339181286

