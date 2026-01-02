try:
  import torch
except Exception:
  torch = None


def CheckCudaAvailability(requireGpu: bool = False):
  """Return GPU availability summary.

  Args:
      requireGpu: if True, raise RuntimeError when CUDA not available.

  Returns:
      dict: {"cudaAvailable": bool, "gpuCount": int}.
  """
  cudaAvailable = False
  gpuCount = 0
  if (torch is not None):
    cudaAvailable = torch.cuda.is_available() if hasattr(torch, "cuda") else False
    gpuCount = torch.cuda.device_count() if cudaAvailable else 0
  summary = {"cudaAvailable": bool(cudaAvailable), "gpuCount": int(gpuCount)}
  if (requireGpu and (not cudaAvailable)):
    raise RuntimeError("CUDA is required but not available.")
  return summary
