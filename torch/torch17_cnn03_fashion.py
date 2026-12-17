# torch 16-2 copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import random

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

from torchvision.datasets import MNIST, FashionMNIST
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
from torchvision.transforms import Compose, ToTensor, Lambda, Resize

transf = Compose([
    Resize(56), # batch,28,28 -> batch,56,56  >> 크기변환
    ToTensor(),     
    # Lambda(lambda x : x.view(-1)), # cnn에서 필요없음
])
# ToTensor() 
# - 이미지 형태(28,28) -> (1, 28, 28) # 토치(채널, 28, 28) , 케라스(28, 28, 채널)
# - 자료형 : unit8 -> float32
# - 픽셀 범위 : 0~255 => 0~1

path = './_data/torch/' #데이터 다운 받을 폴더 
train_dataset = FashionMNIST(path, train=True, download=True, transform=transf)
test_dataset = FashionMNIST(path, train=False, download=True, transform=transf)
#(60000, 1, 28, 28) -> (60000, 1, 56, 56)

##### 배치적용하기
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
# (32, 1, 56, 56)

##### 2. 모델 구성
class CNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(CNN, self).__init__()

        #model.add(Conv2D(64,(3,3), input_dim(56,56,1))
        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size=(3,3), stride=1),
            #(b,1,56,56) -> (b,64,54,54)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2),stride=2), #(b,64,27,27)
            nn.Dropout(0.1),
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64,32, kernel_size=(3,3), stride=1),
            # (b, 64, 27, 27) -> (b, 32, 25, 25)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2)), #(b,64,12,12) 디폴트 stride=2
            nn.Dropout(0.2),
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=(3,3), stride=1), #(n, 16,10,10)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2)), #(n, 16,5, 5)
            nn.Dropout(0.2),
        )

        self.flatten = nn.Flatten()

        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*5*5, 32), #flatten 과 동일 (400,32)
            nn.ReLU(),
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(32,16),
            nn.ReLU(),
        )
        self.output_layer = nn.Linear(16,10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        # x = x.view(x.shape[0], -1) #플래튼
        x = self.flatten(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)

        return x

model = CNN(1).to(DEVICE)
# torch에서는 channel만 input으로 넣어준다. 나머지는 알아서 맞춰준다.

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

# epoch: 10, loss : 0.4259, acc : 0.842,          val_loss:0.3991, val_acc : 0.855
# 최종 Loss : 0.39908685770849833
# 최종 acc : 0.8554313


