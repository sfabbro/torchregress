# Performance Playbook

This guide details best practices for scaling regression models in `torchregress` using modern PyTorch features.

Uncertainty-aware training adds a second constraint to the usual throughput/memory trade-off: the numerics that make a model fast (low-precision matmuls, fused kernels, larger batches) can also change the variance and calibration numbers you report. The rule throughout this page is to **optimise the model in reduced precision but validate and score in float32/float64**, and to measure the effect of every speed-up on both error and calibration rather than on loss alone. The sections below cover AMP, compilation, data loading, and the CUDA test path in that order.

## 1. Automatic Mixed Precision (AMP)

Using `float16` or `bfloat16` can significantly reduce memory usage and speed up training on compatible hardware.

`torchregress` provides a simple wrapper:

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler("cuda")

for x, y in dataloader:
    optimizer.zero_grad()

    with autocast(device_type="cuda", dtype=torch.float16):
        loss = model(x, y)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

`autocast` automatically disables itself when the requested runtime device is unavailable (for example, `device_type="cuda"` on a CPU-only machine).

> **Note**: For A100/H100 GPUs, prefer `torch.bfloat16` as it doesn't strictly require a GradScaler, though using one is still safe. For CPU autocast, prefer `torch.bfloat16`.

## 2. Gradient Accumulation

When your batch size is limited by GPU memory, use gradient accumulation to simulate a larger effective batch size. `torchregress` does not ship a helper for this; the loop below uses plain PyTorch.

```python
# Target effective batch size of 256, actual GPU batch size 64
accum_steps = 256 // 64

optimizer.zero_grad()
for i, (x, y) in enumerate(dataloader):
    loss = loss_fn(model(x), y)
    # Scale so that the accumulated gradient matches the large-batch mean
    (loss / accum_steps).backward()

    # Only step the optimizer every `accum_steps` mini-batches
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

## 3. Torch Compile (PyTorch 2.0+)

`torch.compile` can provide significant speedups by fusing operations. `torchregress` does not wrap it; call it directly on your model.

```python
import torch
from torch.distributions import Distribution

Distribution.set_default_validate_args(False)  # torch's argument checks break the graph
model = MyModel()
model = torch.compile(model, mode="default")  # or "reduce-overhead"
```

Losses, the distribution operators and the calls of fitted calibrators, conformal
predictors and test-time adapters compile with `fullgraph=True`, and a test checks each
one. Fit post-hoc objects, and update test-time adapters, eagerly: a fit runs once, on
the calibration rows.

While `torch.compile` traces, `torchregress` skips its checks on tensor values, so run
a batch eagerly first to catch invalid inputs. Where a value would choose the
algorithm, compiled code takes one path:

- a covariance that is not positive definite raises, where eager code projects it
  (`MultivariateGaussianLoss`) or adds jitter (joint predictives);
- bisections, and the outward search of a `CTI` interval, take a fixed number of steps;
- Monte Carlo moments of joint predictives use the caller's random generators and the
  default number of draws.

`PoissonGaussianLoss`, the multi-source Gaussian losses and `GaussianCopulaSplineHead`
do not compile, since their algorithms depend on the values of their inputs.

### Supported Modes:
- `default`: Balances compile time and runtime performance.
- `reduce-overhead`: Optimizes for small batches (high memory overhead).
- `max-autotune`: Maximum performance (very long compile time).

## 4. Generic Tips

*   **Dataloading**: Always use `num_workers > 0` and `pin_memory=True` in your DataLoaders.
*   **Eval Mode**: Remember `model.eval()` and `torch.no_grad()` during inference to save memory.
*   **TF32**: On Ampere+ GPUs, enable TF32 for a free speedup:
    ```python
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ```
