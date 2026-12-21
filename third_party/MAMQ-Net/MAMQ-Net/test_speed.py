import torch
import time
from mymodel import MAMQ
def benchmark(model, input_tensor, n_warmup=10, n_iter=100):
    """
    
    Args:
        model: PyTorch 模型
        input_tensor: 输入张量，形状 (1, 3, 512, 512)，已在正确设备上
        n_warmup: 预热次数，让 CUDA 内核完成加载、显存分配稳定
        n_iter: 正式计时的推理次数，取平均值
    """
    model.eval() 
    device = input_tensor.device


    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(input_tensor)
    torch.cuda.synchronize()  


    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    mem_before = torch.cuda.memory_allocated(device)  


    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.no_grad():
        for _ in range(n_iter):
            start_event.record()
            output = model(input_tensor)
            end_event.record()
            torch.cuda.synchronize() 


    end_time = time.perf_counter()

    # -------- 统计 --------
    total_time_ms = (end_time - start_time) * 1000
    avg_latency_ms = total_event_time = start_event.elapsed_time(end_event) / n_iter if n_iter > 0 else 0

    avg_latency_wall = total_time_ms / n_iter
    fps = 1000 / avg_latency_wall

    peak_mem = torch.cuda.max_memory_allocated(device)
    mem_increase = peak_mem - mem_before  

    print("=" * 50)
    print(f"📌 输入尺寸: {tuple(input_tensor.shape)}")
    print(f"📌 推理次数: {n_iter} 次 (预热 {n_warmup} 次)")
    print("-" * 50)
    print(f"⏱️  平均延迟 (Wall-clock): {avg_latency_wall:.2f} ms")
    print(f"🚀 等效 FPS:              {fps:.1f}")
    print("-" * 50)
    print(f"💾 模型权重占用显存:      {mem_before / 1024**2:.1f} MB")
    print(f"💾 推理峰值显存 (总计):   {peak_mem / 1024**2:.1f} MB ({peak_mem / 1024**3:.2f} GB)")
    print(f"💾 推理额外占用 (激活值): {mem_increase / 1024**2:.1f} MB")
    print("=" * 50)

    return output
if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MAMQ().to(device)
    dummy_input = torch.randn(1, 3, 512, 512, device=device)

    output = benchmark(model, dummy_input, n_warmup=10, n_iter=100)