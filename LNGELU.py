import torch
import clip
import time
import custom_fused_ops
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------
# 1. THE CUSTOM MODULE WRAPPER
# CLIP passes 3D tensors [Seq_Len, Batch, Hidden_Dim].
# Our custom C++ kernel expects a 2D tensor [Rows, Cols].
# We write a quick wrapper to flatten, run the kernel, and reshape.
# ---------------------------------------------------------
class CustomFusedLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim

    def forward(self, x):
        # Save original shape and dtype (which is likely torch.float16)
        original_shape = x.shape 
        original_dtype = x.dtype 
        
        # Flatten to 2D
        x_flat = x.reshape(-1, self.hidden_dim)
        
        # Cast up to float32 so our C++ float4 pointers don't crash
        x_fp32 = x_flat.float()
        
        out_fp32 = custom_fused_ops.run(x_fp32)
        
        # Cast back down to FP16 before giving it back to CLIP
        out_flat = out_fp32.to(original_dtype)
        
        # Reshape back to 3D
        return out_flat.reshape(original_shape)


# ---------------------------------------------------------
# 2. THE MONKEY PATCHING FUNCTION
# recursively hunts through a model and replaces layers
# ---------------------------------------------------------
def inject_custom_kernel(module):
    for name, child in module.named_children():
      
        if isinstance(child, nn.LayerNorm):
            setattr(module, name, CustomFusedLayer(hidden_dim=768))
        else:

            inject_custom_kernel(child)


print("Loading standard CLIP model...")
 

clip_model, _ = clip.load("ViT-B/32", device=device)

print("test...")
import copy
custom_clip_model = copy.deepcopy(clip_model)

# Inject the custom C++ kernel into the cloned model!
inject_custom_kernel(custom_clip_model)
print("Injection complete. Native LayerNorms replaced with Custom Fused C++.\n")


# Create dummy image data (Batch of 16 images)
dummy_images = torch.randn(16, 3, 224, 224).to(device).half()

# WARMUP
print("Warming up GPUs...")
with torch.no_grad():
    _ = clip_model.encode_image(dummy_images)
    _ = custom_clip_model.encode_image(dummy_images)

print("Starting 100-batch race...\n")

# RACER 1: Standard PyTorch CLIP
torch.cuda.synchronize()
start = time.time()
with torch.no_grad():
    for _ in range(100):
        _ = clip_model.encode_image(dummy_images)
torch.cuda.synchronize()
native_time = time.time() - start

# RACER 2: Your Custom C++ CLIP
torch.cuda.synchronize()
start = time.time()
with torch.no_grad():
    for _ in range(100):
        _ = custom_clip_model.encode_image(dummy_images)
torch.cuda.synchronize()
custom_time = time.time() - start

# --- RESULTS ---
print(" --- CLIP MODEL SHOWDOWN --- ")
print(f"Standard PyTorch CLIP: {native_time:.4f} seconds")
print(f"Custom C++ Injected CLIP: {custom_time:.4f} seconds")

if custom_time < native_time:
    speedup = (native_time / custom_time) - 1
    print(f"\n🔥 Your custom kernel made the model {speedup * 100:.1f}% faster!")