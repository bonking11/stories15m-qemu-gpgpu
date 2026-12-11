# Stories15M 与 QEMU 虚拟 GPU 混合推理

用 [llama2.c](https://github.com/karpathy/llama2.c) 运行 Stories15M，把 **第 0 层的 Q 投影**交给 [RISC-V 虚拟 GPGPU](https://github.com/Eclipse-Arrebol/gpgpu_driver) 执行。应用拿到 GPU 算出的 Q 后，继续执行 RoPE、注意力和后续层。其余计算仍在 CPU 上。目标是把真实推理算子接入虚拟设备并验证正确性，不是将整个模型搬到 GPU，也不主张有性能提升。

## 实测结果

环境：外层 Ubuntu 24.04，QEMU 内的 openEuler RISC-V 客体有 1 GiB 普通内存。虚拟 GPU 提供 256 MiB，应用只映射 64 MiB。

| 项目 | openEuler 实测结果 |
| --- | --- |
| 单独验证真实 Q 投影 | `288/288` 项通过，最大绝对误差 `4.7683716e-07` |
| 接回生成流程 | `GPU launches=32, CPU-verified=32`，最大绝对误差 `2.8610229e-06` |
| 生成文字对照 | 去掉运行库的三行 `gpuInit` 日志后，固定输入生成的文本与 CPU 版逐字节一致 |

生成前缀：`Once upon a time, there was a little girl named Lily.`。输入固定为 `Once upon a time`，使用贪心选 token（`-t 0`），最多运行 32 步。结论只覆盖本次配置和输入，不等于验证了所有输入或 token ID 序列。

## 代码怎么接起来

1. CPU 的 `matmul()` 按 `W[输出][输入]` 取权重，虚拟 GPU 的 GEMM 按 `B[输入][输出]` 取权重。初始化时转置一次，再上传权重、核函数和参数。
2. 在 `forward()` 的第 0 层 Q 投影处，每个位置上传归一化后的输入，派发 `M=1, K=288, N=288`，即 9 个块、每块 32 个线程。读回结果到 `s->q`，直接供后续 RoPE 使用。
3. `QPROJ_VERIFY=1` 时，另算一份 CPU Q，以 `max(1e-4, 1e-5 * abs(CPU 值))` 为逐项容差。CPU 结果不覆盖 `s->q`。GPU 出错、结果非有限或对照超差会终止执行，不回退到 CPU。

```text
Stories15M (llama2.c) -> layer 0 Q -> libgpgpu -> Linux PCI driver
        ^                                            |
        +--- s->q <- readback <- QEMU GPGPU GEMM <----+
```

## 复现步骤

### 1. 准备已有环境和模型

沿用已能枚举设备、加载 `gpgpu_drv.ko` 并跑通 GEMM 算例的配套 QEMU 和 openEuler。外层 Ubuntu 的驱动源码目录约定为 `$HOME/gpgpu-lab/gpgpu-driver`，实测驱动版本为 [`aad1db5`](https://github.com/Eclipse-Arrebol/gpgpu_driver/tree/aad1db50beed7110edb927499f0c20c270302e37)。QEMU 必须是实现了 `gpgpu` 设备的配套构建，不是 Ubuntu 软件仓库里的标准 QEMU。

将本仓库检出到 `$HOME/gpgpu-lab/stories15m`。在该目录下载依赖，下面的 `llama2.c` 版本已通过补丁应用检查。本仓库不包含上游程序、模型权重或磁盘镜像。

```bash
cd "$HOME/gpgpu-lab/stories15m" &&
upstream=https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb &&
curl -fL "$upstream/run.c" -o run.c &&
curl -fL "$upstream/tokenizer.bin" -o tokenizer.bin &&
curl -fL https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin -o stories15M.bin
```

QEMU 的原启动命令如下。运行中的机器不需要重复启动：

```bash
cd "$HOME/gpgpu-lab/guest" &&
../qemu-build/qemu-system-riscv64 \
    -machine virt,pflash0=pflash0,pflash1=pflash1,acpi=off \
    -L ../qemu-camp-2026-exper-Eclipse-Arrebol-main/pc-bios \
    -m 1G -smp 2 -nographic \
    -blockdev node-name=pflash0,driver=file,read-only=on,filename=RISCV_VIRT_CODE.fd \
    -blockdev node-name=pflash1,driver=file,filename=RISCV_VIRT_VARS.fd \
    -drive file=openEuler-24.03-LTS-SP2-riscv64.qcow2,format=qcow2,id=hd0,if=none \
    -device virtio-blk-device,drive=hd0 \
    -device gpgpu,vram_size=268435456 \
    -device virtio-net-device,netdev=net0 \
    -netdev user,id=net0
```

### 2. 在外层 Ubuntu 构建

以下命令从未修改的 `run.c` 新建 GPU 副本；已经应用过补丁的 `run_gpu.c` 不需要再打补丁。

```bash
src="$HOME/gpgpu-lab/gpgpu-driver"
cd "$HOME/gpgpu-lab/stories15m" &&
cp -i run.c run_gpu.c &&
git apply --check integrate-qproj.patch &&
git apply integrate-qproj.patch &&
make -C "$src/kernels" ARCH=rv32imf_zicsr_zifencei gemm.bin &&
make -C "$src/lib" CC=riscv64-linux-gnu-gcc AR=riscv64-linux-gnu-ar libgpgpu.a &&
riscv64-linux-gnu-gcc -O2 -static run.c -o run_cpu -lm &&
riscv64-linux-gnu-gcc -O2 -static -I"$src/lib" -I"$src/lib/include" \
    run_gpu.c qproj_gpu.c "$src/lib/libgpgpu.a" -o run_gpu -lm
```

要归档可复现的输入，在外层 Ubuntu 记录源文件及二进制的 SHA-256 和 GPGPU 提交：

```bash
sha256sum run.c run_cpu run_gpu tokenizer.bin stories15M.bin "$src/kernels/gemm.bin"
git -C "$src" rev-parse HEAD
```

### 3. 在 openEuler 验收

在外层 Ubuntu 当前工作目录下开启传输服务，只提供这次运行所需的文件：

```bash
transfer=$(mktemp -d) &&
cp run_cpu run_gpu tokenizer.bin stories15M.bin verify_story.sh \
    "$src/kernels/gemm.bin" "$transfer/" &&
python3 -m http.server 8765 --bind 127.0.0.1 --directory "$transfer"
```

在 openEuler 的 `root` 终端执行：

```bash
mkdir -p /root/stories15m && cd /root/stories15m &&
curl -fLO http://10.0.2.2:8765/run_cpu &&
curl -fLO http://10.0.2.2:8765/run_gpu &&
curl -fLO http://10.0.2.2:8765/tokenizer.bin &&
curl -fLO http://10.0.2.2:8765/stories15M.bin &&
curl -fLO http://10.0.2.2:8765/verify_story.sh &&
curl -fL -o /tmp/gemm.bin http://10.0.2.2:8765/gemm.bin &&
chmod u+x run_cpu run_gpu &&
{ [ -c /dev/gpgpu ] || insmod /root/gpgpu-driver/gpgpu_drv.ko; } &&
sh verify_story.sh
```

如果这些文件已在客体中，只需在 `/root/stories15m` 运行 `sh verify_story.sh`。脚本不重新编译也不下载模型，只要求驱动和 `/tmp/gemm.bin` 可用。它会为每轮保留独立的 `verify-story.*` 目录，记录 CPU 文本、GPU 原始输出、过滤后的文本和两边各自的日志。传输完成后可在外层 Ubuntu 按 `Ctrl+C` 结束 HTTP 服务。

验收必须同时满足：GPU 启动次数大于零，启动次数等于 CPU 逐次验算次数，生成文字对照通过。只看到故事，不能据此判断 GPU 是否参与。

## 文件说明

- `integrate-qproj.patch`：只改 `run_gpu.c` 副本，保留 CPU 版本。
- `qproj_gpu.c`、`qproj_gpu.h`：管理 GPU 缓冲区、一次性上传权重、派发和读回 Q。
- `test_qproj.c`：读取实际模型捕获的 `qproj_ref.bin`，独立验证一笔 Q 投影。参考文件按顺序存放归一化后的输入、CPU 布局的权重和 CPU 输出，分别是 288、288×288、288 个 FP32 值；该文件不随仓库分发。
- `verify_story.sh`：验证固定输入的完整生成。

## 上游与许可证

本仓库提供 Stories15M 推理接入、数值对照和验收代码。`integrate-qproj.patch` 修改 [llama2.c](https://github.com/karpathy/llama2.c) 的推理入口，随附其 [MIT 许可证](LICENSE.llama2.c)。虚拟 GPU 设备、Linux 驱动、运行时库及 GEMM 核函数来自配套上游项目，未在本仓库中复制。
