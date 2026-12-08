print("hello world")

import torch
print(torch.__version__)
# hello world
# 2.15.0+cu13

import torch

print('1. torch 버전:', torch.__version__, flush=True)

print('2. CUDA 확인 시작', flush=True)

cuda_available = torch.cuda.is_available()

print('3. CUDA 사용 가능 여부:', cuda_available, flush=True)

print('4. GPU 개수:', torch.cuda.device_count(), flush=True)

print('5. CUDA 버전:', torch.version.cuda, flush=True)