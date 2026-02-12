import torch
import triton
print("Torch version:", torch.version.cuda)
print("Triton version:", triton.__version__)

import transformers
print("Transformers version", transformers.__version__)

try:
    import vllm
    print("vLLM loaded ok.")
except ImportError:
    print("Could not import vLLM.")
except Exception as e:
    print(e)

try:
    import flash_attn
    print("flash_attn version", flash_attn.__version__)
except ImportError:
    print("Could not import flash_attn.")
except Exception as e:
    print(e)