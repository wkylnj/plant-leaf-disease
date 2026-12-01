import torch, platform
print('PROBE OK', platform.python_version(), torch.__version__, torch.cuda.is_available())
