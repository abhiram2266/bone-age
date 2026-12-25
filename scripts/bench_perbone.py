"""Speed and memory of one per-bone training step (under a minute)."""
import time

import torch

from boneage.perbone import N, PerBoneNet, loss_fn

free, total = torch.cuda.mem_get_info()
torch.cuda.set_per_process_memory_fraction(min(0.95, (free - (250 << 20)) / total))
m = PerBoneNet(True).cuda().train()
opt, sc = torch.optim.AdamW(m.parameters(), 1e-6), torch.amp.GradScaler("cuda")
for b in (4, 6):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x, s, y = torch.randn(b, N, 1, 160, 160).cuda(), torch.ones(b, 1).cuda(), torch.full((b,), 120.0).cuda()
        n, t = -3, None
        while n < 0 or time.time() - t < 12:
            with torch.autocast("cuda"):
                f, a, _, sp = m(x, s)
            sc.scale(loss_fn(f, a, sp, y)).backward()
            sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            n += 1
            if n == 0:
                t = time.time()
        print(f"batch {b}: {b * n / (time.time() - t):.1f} hands/s, peak {torch.cuda.max_memory_reserved() >> 20} MiB", flush=True)
    except torch.cuda.OutOfMemoryError:
        print("batch", b, "does not fit", flush=True)
