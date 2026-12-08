import torch 

print('torch 버전:', torch.__version__)

cuda_available = torch.cuda.is_available()
print('CUDA 사용 가능 여부:', cuda_available)

gpu_count = torch.cuda.device_count()
print('사용 가능 GPU 갯수 :', gpu_count)

if cuda_available:
    device = torch.cuda.current_device()
    print('현재 사용중인 GPU 장치 ID :', device)
    print('현재 GPU 이름:', torch.cuda.get_device_name(device))
    print('GPU 메모리 :', torch.cuda.get_device_properties(0).total_memory /1024**3,'GB')

else:
    print('GPU 없음')

print('CUDA 버전:', torch.version.cuda)
cudnn_version = torch.backends.cudnn.version()
if cudnn_version is not None:
    print('cuDNN 버전:', cudnn_version)
else:
    print('cuDNN 없음')


# torch 버전: 2.15.0+cu132
# CUDA 사용 가능 여부: True
# 사용 가능 GPU 갯수 : 1
# 현재 사용중인 GPU 장치 ID : 0
# 현재 GPU 이름: NVIDIA GeForce RTX 4060 Laptop GPU
# GPU 메모리 : 7.99560546875 GB
# CUDA 버전: 13.2
# cuDNN 버전: 92600



