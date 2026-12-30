import gc
import sys
import torch

def clear_mem(objs=None):
    if objs is not None:
        for x in objs:
            del x
    if hasattr(sys, "last_traceback"):
        del sys.last_traceback
    if hasattr(sys, "last_value"):
        del sys.last_value
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        free_b, tot_b = torch.cuda.mem_get_info()
        print(f"VRAM free: {free_b / 1024**3:.2f} / {tot_b / 1024**3:.2f} GB")

clear_mem()