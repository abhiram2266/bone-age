"""Compare training speed and memory of candidate networks (about a minute)."""
import sys
import time

import torch
from boneage.model import WholeHandNet

free, total = torch.cuda.mem_get_info()
print("free MiB", free >> 20, flush=True)
# Fail with a clear error instead of spilling into slow system memory.
cap = int(sys.argv[1]) if len(sys.argv) > 1 else (free >> 20) - 250  # MiB
torch.cuda.set_per_process_memory_fraction(min(0.95, (cap << 20) / total))
for name, size, b in (("efficientnet_v2_s", 640, 4), ("efficientnet_v2_s", 512, 6),
                      ("efficientnet_b0", 640, 8), ("convnext_tiny", 512, 6)):
    m = opt = x = loss = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        m = WholeHandNet(False, name).cuda().train()
        opt, sc = torch.optim.AdamW(m.parameters(), 1e-6), torch.amp.GradScaler("cuda")
        x, sex = torch.randn(b, 1, size, size, device="cuda"), torch.ones(b, 1, device="cuda")

        def step():
            with torch.autocast("cuda"):
                out = m(x, sex)
            sc.scale((out.float() - 120).abs().mean() / 41).backward()
            sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

        for _ in range(4):
            step()
        n, t = 0, time.time()
        while time.time() - t < 7:
            step(); n += 1
        print(f"{name} {size}px batch {b}: {b * n / (time.time() - t):.1f} img/s over {n} steps, "
              f"peak {torch.cuda.max_memory_reserved() >> 20} MiB", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(name, size, b, "OOM", flush=True)
