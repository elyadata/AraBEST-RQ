import gc
from typing import Optional

from torch.cuda import mem_get_info


def get_vram():
    """
    Returns the current VRAM usage of the GPU in GB.

    This function queries the GPU to get the amount of free and total VRAM,
    and returns a formatted string showing the used VRAM and total VRAM in gigabytes.

    Returns:
        str: A formatted string representing the current VRAM usage,
             showing the used VRAM and total VRAM in GB, e.g., "VRAM: 4.50/8.00GB".
    """
    free = mem_get_info()[0] / 1024 ** 3  # Free VRAM in GB
    total = mem_get_info()[1] / 1024 ** 3  # Total VRAM in GB

    return f"VRAM: {total - free:.2f}/{total:.2f} GB"


def free_memory(obj: Optional[object] = None) -> None:
    """
    Frees GPU and CPU memory by deleting a specified object,
    running garbage collection, and clearing CUDA memory.

    Parameters:
    -----------
    obj : Optional[object]
        The object to delete from memory, if provided.
        Use this to explicitly remove tensors or large variables.

    Returns:
    --------
    None
    """
    if obj is not None:
        del obj  # Explicitly delete the object if provided.

    # Run garbage collection to free unused memory.
    gc.collect()

    # Clear CUDA memory and ensure synchronization.
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
