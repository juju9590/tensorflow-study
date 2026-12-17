# keras 39 copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import random

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

from torchvision.datasets import FashionMNIST,CIFAR10,CIFAR100
from torch.utils.data import TensorDataset, DataLoader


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
from torchvision.transforms import Compose, ToTensor, Lambda # transforms = 전처리

transf = Compose([  # 파이프라인처럼 구조 맞춰주기
    ToTensor(),     # 형태 맞춰주기 (아래)
    Lambda(lambda x : x.view(-1)), # reshape
])
# ToTensor() 
# - 이미지 형태(28,28) -> (1, 28, 28) # 토치(채널, 28, 28) , 케라스(28, 28, 채널)
# - 자료형 : unit8 -> float32
# - 픽셀 범위 : 0~255 => 0~1

path = './_data/torch/' #데이터 다운 받을 폴더 
train_dataset = CIFAR100(path, train=True, download=True, transform=transf)
test_dataset = CIFAR100(path, train=False, download=True, transform=transf)

##### 배치적용하기
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

##### 2. 모델 구성
class DNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(DNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features,128),
            nn.ReLU(),
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Linear(128,64),
            nn.ReLU(),
            # nn.MaxPool2d(),
        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(64,32),
            nn.ReLU(),
        )
        self.output_layer = nn.Linear(32,100)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)

        return x

model = DNN(32*32*3).to(DEVICE)

#3. 컴파일, 훈련
criterion =nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4) #0.0001

def train(model, criterion, optimizer, loader):
    model.train()
    epoch_loss = 0
    epoch_acc = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()

        hypethesis = model(x_batch)
        loss = criterion(hypethesis, y_batch)

        loss.backward()
        optimizer.step()

        y_predict = torch.argmax(hypethesis, axis=1)
        acc = (y_predict == y_batch).float().mean() #배치에 대한 acc

        epoch_loss += loss.item()
        epoch_acc += acc

    return epoch_loss/len(loader), epoch_acc/len(loader)


def evaluate(model, criterion, loader):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        
                hypethesis = model(x_batch)
                loss = criterion(hypethesis, y_batch)
        
                y_predict = torch.argmax(hypethesis, axis=1)
                acc = (y_predict == y_batch).float().mean() 
        
                epoch_loss += loss.item()
                epoch_acc += acc
        
        return epoch_loss/len(loader), epoch_acc/len(loader)


EPOCH = 10
for epoch in range(1, EPOCH+1):
    loss, acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'epoch: {epoch}, loss : {loss:.4f}, acc : {acc:.3f},\
          val_loss:{val_loss:.4f}, val_acc : {val_acc:.3f}')


#4. 평가, 예측
loss, acc = evaluate(model, criterion, test_loader)
print('최종 Loss :', loss)
print('최종 acc :', acc.detach().cpu().numpy())

# epoch: 10, loss : 3.8623, acc : 0.100,          val_loss:3.8147, val_acc : 0.113
# 최종 Loss : 3.814721900434159
# 최종 acc : 0.11341853


