import torch
import torchvision # Убедитесь, что torchvision импортирован для доступа к его версии

print(f"PyTorch version: {torch.version}") # <-- Используйте version
print(f"Torchvision version: {torchvision.version}") # <-- Используйте version
cuda_available = torch.cuda.is_available()
print(f"CUDA available: {cuda_available}")

if cuda_available:
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print(f"Current CUDA device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")

    if hasattr(torch.version, 'cuda'):
        print(f"CUDA version (PyTorch compiled with): {torch.version.cuda}")
    else:
        print("torch.version.cuda attribute not found (might be an older PyTorch or specific build).")

    # Версия cuDNN
    if hasattr(torch.backends, 'cudnn') and hasattr(torch.backends.cudnn, 'version'):
        try:
            print(f"cuDNN version (PyTorch linked with): {torch.backends.cudnn.version()}")
        except Exception as e:
            print(f"Could not get cuDNN version: {e}")
    else:
        print("torch.backends.cudnn.version() not available or cuDNN not fully integrated/enabled.")

    try:
        x = torch.rand(3, 3).cuda() # или .to('cuda')
        print(f"Tensor on CUDA: {x}")
        print(f"Tensor device: {x.device}")
    except Exception as e:
        print(f"Error during simple CUDA tensor test: {e}")
else:
    print("CUDA not available. YOLO will run on CPU.")

if hasattr(torchvision.ops, 'nms'):
    print("torchvision.ops.nms is available.")
else:
    print("torchvision.ops.nms is NOT available.")