"""GPU/CUDA/PyTorch environment reporting, used by verify_env.py and status.py."""
import torch


def gpu_report() -> dict:
    report = {
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["gpu_memory_gb"] = round(props.total_memory / 1024 ** 3, 2)
        report["gpu_count"] = torch.cuda.device_count()
    return report


def recommend_batch_size(gpu_memory_gb: float) -> str:
    if gpu_memory_gb < 12:
        return "4-8 (try 8 first, drop to 4 on OOM)"
    if gpu_memory_gb < 16:
        return "8-16"
    if gpu_memory_gb < 24:
        return "16"
    return "16, or scale up after measuring headroom"
