import sys
import time

def verify():
    print("=" * 60)
    print("NeuroScan AI - Environment & GPU Verification")
    print("=" * 60)
    print(f"Python Version: {sys.version}")

    try:
        import torch
        print(f"PyTorch Version: {torch.__version__}")
    except ImportError as e:
        print(f"[FAIL] PyTorch could not be imported: {e}")
        return False

    try:
        import torchvision
        print(f"Torchvision Version: {torchvision.__version__}")
    except ImportError as e:
        print(f"[FAIL] Torchvision could not be imported: {e}")
        return False

    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available (torch.cuda.is_available()): {cuda_available}")

    if not cuda_available:
        print("[FAIL] CUDA is NOT available to PyTorch!")
        return False

    print(f"CUDA Version (torch.version.cuda): {torch.version.cuda}")
    device_count = torch.cuda.device_count()
    print(f"Device Count: {device_count}")

    current_device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(current_device)
    print(f"Current Device Index: {current_device}")
    print(f"GPU Device Name: {device_name}")

    # GPU Memory info
    total_mem = torch.cuda.get_device_properties(current_device).total_memory / (1024 ** 2)
    print(f"Total VRAM: {total_mem:.2f} MB")

    print("\nExecuting GPU Tensor Operations...")
    # Tensor creation on GPU
    start_time = time.time()
    a = torch.randn(2000, 2000, device="cuda")
    b = torch.randn(2000, 2000, device="cuda")
    print(" - Tensor creation on GPU: SUCCESS")

    # Matrix multiplication on GPU
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    elapsed = time.time() - start_time
    print(f" - Matrix multiplication (2000x2000 matmul) synchronized: SUCCESS in {elapsed:.4f}s")
    print(f" - Output tensor shape: {c.shape}, device: {c.device}, dtype: {c.dtype}")

    # Memory usage check
    mem_allocated = torch.cuda.memory_allocated(current_device) / (1024 ** 2)
    mem_reserved = torch.cuda.memory_reserved(current_device) / (1024 ** 2)
    print(f" - VRAM Allocated: {mem_allocated:.2f} MB")
    print(f" - VRAM Reserved: {mem_reserved:.2f} MB")

    print("\n[SUCCESS] Environment and GPU verification passed flawlessly!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = verify()
    if not success:
        sys.exit(1)
