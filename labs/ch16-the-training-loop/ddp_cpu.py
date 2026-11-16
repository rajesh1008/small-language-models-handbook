"""Lab 16f: data parallelism and sharding on one CPU, with two processes standing in for two GPUs.

1. DDP over gloo: two ranks, each with half the batch. After backward, DDP has averaged gradients;
   check they equal a single process's gradient on the whole batch.
2. FSDP (fully_shard): each rank holds half of every parameter between steps; report what each rank stores.
3. Print the ZeRO memory table for the book's models (arithmetic, 16 bytes per parameter with AdamW).
"""
import json, os, sys, time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from common16 import HERE, batcher, data, model


def worker(rank, world, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29531")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    d = data(); gb = batcher(d["train"])
    x, y = gb(16, torch.Generator().manual_seed(3))
    xs, ys = x.chunk(world)[rank], y.chunk(world)[rank]
    from torch.nn.parallel import DistributedDataParallel as DDP
    m = DDP(model())
    m(xs, ys)[1].backward()
    g = torch.cat([p.grad.flatten() for p in m.parameters()])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    t = time.time()
    g2 = torch.Generator().manual_seed(10 + rank)
    for _ in range(20):
        a, b = gb(8, g2)
        opt.zero_grad(); m(a, b)[1].backward(); opt.step()
    ddp_ms = (time.time() - t) / 20 * 1000
    # FSDP2: shard every block and the root module across ranks
    from torch.distributed.fsdp import fully_shard
    f = model()
    full_numel = sum(p.numel() for p in f.parameters())
    for blk in f.blocks:
        fully_shard(blk)
    fully_shard(f)
    local = sum(p.to_local().numel() for p in f.parameters())
    f(xs, ys)[1].backward()
    if rank == 0:
        torch.save(g, HERE / "ddp-grad.pt")
        q.put({"ddp_ms_per_step": round(ddp_ms), "fsdp_full_params": full_numel, "fsdp_local_params_rank0": local})
    dist.barrier(); dist.destroy_process_group()


def zero_table():
    rows = []
    for name, P in (("sparrow-30m", 32.3e6), ("Qwen3-1.7B", 1.7e9), ("7B", 7e9)):
        for N in (1, 8):
            w, g, o = 2 * P, 2 * P, 12 * P            # bf16 weights and grads, fp32 master + Adam m, v
            rows.append({"model": name, "gpus": N,
                         "DDP": (w + g + o) / 2**30,
                         "ZeRO-1": (w + g + o / N) / 2**30,
                         "ZeRO-2": (w + g / N + o / N) / 2**30,
                         "ZeRO-3/FSDP": (w + g + o) / N / 2**30})
    return rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    q = mp.get_context("spawn").SimpleQueue()
    mp.spawn(worker, args=(2, q), nprocs=2, join=True)
    r = q.get()
    d = data(); gb = batcher(d["train"])
    x, y = gb(16, torch.Generator().manual_seed(3))
    m = model(); m(x, y)[1].backward()
    g1 = torch.cat([p.grad.flatten() for p in m.parameters()])
    gd = torch.load(HERE / "ddp-grad.pt"); (HERE / "ddp-grad.pt").unlink()
    rel = ((gd - g1).norm() / g1.norm()).item()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3); g2 = torch.Generator().manual_seed(10)
    t = time.time()
    for _ in range(20):
        a, b = gb(16, g2); opt.zero_grad(); m(a, b)[1].backward(); opt.step()
    single_ms = (time.time() - t) / 20 * 1000
    out = {"ddp_vs_single_grad_rel_diff": rel, "ddp_ms_per_step_2x8": r["ddp_ms_per_step"], "single_ms_per_step_16": round(single_ms),
           "fsdp_full_params": r["fsdp_full_params"], "fsdp_local_params_rank0": r["fsdp_local_params_rank0"]}
    print(json.dumps(out, indent=1))
    print(f"{'model':<12}{'GPUs':>5}{'DDP':>9}{'ZeRO-1':>9}{'ZeRO-2':>9}{'ZeRO-3':>9}   GiB per GPU, before activations")
    for z in zero_table():
        print(f"{z['model']:<12}{z['gpus']:>5}{z['DDP']:>9.2f}{z['ZeRO-1']:>9.2f}{z['ZeRO-2']:>9.2f}{z['ZeRO-3/FSDP']:>9.2f}")
    (HERE / "results-ddp.json").write_text(json.dumps({**out, "zero": zero_table()}))
