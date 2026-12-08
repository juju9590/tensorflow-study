import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device :',DEVICE )

#1. 데이터
datasets = load_iris()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state= 1235,
    stratify=y,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 파이토치로 바꾸기
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)

#2. 모델구성
model = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 3),

).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss() 
#sparse categorical cross entropy + Softmax + unsqeeze 의 역할을 동시에 함
#위 역할을 대신 해주기 때문에 토치에서는 따로 원핫 하지 않음
optimizer = optim.Adam(model.parameters(), lr=0.01) #

def train(model, criterion, optimizer, x, y):
    # model.train()
    optimizer.zero_grad() # 토치는 기울기를 보관하고 더해주기 때문에 초기화를 시켜준다.

    # 순전파
    hypothesis = model(x)
    loss = criterion(hypothesis, y)

    # 역전파
    loss.backward() #그라디언트(기울기) 계산
    optimizer.step() #웨이트(w) 갱신

    return loss.item()

epochs = 200
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print('epochs:{}, loss: {}'.format(epoch, loss)) # 200번의 순전파 + 역전파
    
#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)
    return loss2.item() # 201번째 순전파만 (역전파X), 추론은 이것만 돌리는거...

last_loss = evaluate(model, criterion, x_test, y_test)
print('최종 loss :', last_loss)

y_predict = model(x_test)
# print(y_predict[0])
# # tensor([ 79.0798,  38.7727, -80.1424], device='cuda:0', grad_fn=<SelectBackward0>)

y_predict = torch.argmax(y_predict, dim=1)
print(y_predict[0]) #tensor(0, device='cuda:0')

y_predict = y_predict.detach().cpu().numpy()
print(y_predict[0]) #0

y_test = y_test.detach().cpu().numpy()
acc_score = accuracy_score(y_test, y_predict)
print("acc_score:", acc_score)
# acc_score: 1.0












