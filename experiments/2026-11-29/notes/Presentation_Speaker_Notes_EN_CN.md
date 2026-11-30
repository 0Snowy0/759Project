# ECE 759 — Presentation Speaker Notes / 中英文讲解

**Primary presentation:** `ECE759_Final_Presentation_Extended.pptx` (10 slides)
**Alternative:** `ECE759_Official_6_Slide_Presentation.pptx` (exact official section structure)
**Planned talk:** 6–8 minutes, plus Q&A. Adjust to the actual time limit.

## Slide 1 — Project title
**English:** Our project compares sequential C++, OpenMP CPU parallelism, and CUDA GPU parallelism for a controlled MD5 keyspace search. We will emphasize the GPU keyspace generator, multi-target direct lookup, and the difference between kernel-level and complete-process performance.

**中文要点：** 介绍三种实现，强调研究重点是并行性能，而不是实际账户密码攻击。展示的是本地生成的 synthetic target hashes。

## Slide 2 — What and Why
**English:** Every password candidate can be evaluated independently, so this is a natural example of massively parallel work. However, making a GPU kernel fast does not guarantee that a whole program becomes faster. We measure the practical crossover as workload size grows.

**中文要点：** MD5 候选可以独立并行；真正关心 GPU 在多大工作量下能摊薄初始化和调度开销。MD5 仅用于课堂计算实验，不适合现实密码安全存储。

## Slide 3 — Challenges
**English:** Our challenges were: representing large search spaces with 64-bit indices, generating fixed-length candidates correctly on the GPU, writing multi-target matches without races, and measuring CPU and GPU under a consistent timing definition.

**中文要点：** 62^7 = 3,521,614,606,208，必须用 64-bit；注意 leading zeros；多个线程同时写结果需要原子操作；比较 speedup 必须统一计时。

## Slide 4 — Implementation
**English:** Each chunk is assigned to a grid. A GPU thread with global ID t visits candidate offsets t, t + S, t + 2S, where S is the total number of threads in the grid. Each index is decoded into a fixed-length base-B password. We compute its MD5 digest once and compare it against every target. An atomic compare-and-swap safely records the first winner for each target.

**中文要点：** grid-stride 保证没有重复或漏掉索引；候选生成顺序与 CPU 一致；Direct lookup 计算一次 MD5，然后逐个匹配目标；atomicCAS 防止冲突。Benchmark 会完整扫描范围。

## Slide 5 — Setup and Correctness
**English:** We ran two separate experiments on Euler: 225 fair comparison runs with five repeats, and 81 CUDA tuning runs with three repeats. All reported full-range hash counts and successful target recovery. A separate two-target test correctly found 0000000 and 1234567 at their expected indices.

**中文要点：** 共 306 个 measured runs。225 组公平实验比较进程级 runtime；81 组专门测试 block/target/N 的 kernel throughput。不要把不同测量范围混用。

## Slide 6 — Full-process Runtime
**English:** With one target, Serial CPU takes around 1.471 seconds at ten million candidates, OpenMP with four logical threads takes 0.449 seconds, and CUDA takes 0.292 seconds. But CUDA is slower for 100,000 candidates, showing a clear workload-size crossover.

**中文要点：** 橙色 CUDA 线较平，固定开销占多数，N 增大才开始有优势。这幅图用 log y 轴。

## Slide 7 — Fair Speedup
**English:** We define speedup as the Serial median whole-process time divided by the other implementation's median whole-process time. At ten million candidates, CUDA reaches 5.04 times speedup over Serial and about 1.54 times over OpenMP-4. At 100,000 candidates, its speedup is only 0.07 times—slower, not faster.

**中文要点：** 0.07× 要解释为慢约 14 倍。绝不能用 kernel-only throughput 与 CPU 完整运行时间计算速度提升。

## Slide 8 — CUDA Tuning
**English:** At ten million candidates, 128 threads per block gives the highest measured kernel throughput among our tested 128, 256 and 512 settings. For one target, it reaches 3.631 billion candidate MD5 hashes per second. Extending from one to sixteen targets reduces that kernel throughput by roughly 6.4 percent.

**中文要点：** 这个 3.63 billion hashes/s 仅仅是 CUDA kernel 层；还没有 Nsight 硬件数据，不能推断具体瓶颈，也不能说 128 在所有机器上最优。

## Slide 9 — Kernel vs Process
**English:** With ten million candidates and one target, CUDA kernel events show only about 2.62 milliseconds, whereas the search API takes 105 milliseconds and the entire spawned process takes 292 milliseconds. This difference includes initialization, allocation, transfers and other host runtime costs, which we have not individually profiled.

**中文要点：** 三个时间定义分别是 kernel、API、整段 subprocess；大部分时间并非计算 MD5 核函数。我们只知道是非 kernel 开销，不能确定每种开销具体占比。

## Slide 10 — Takeaway and plan by Dec 7
**English:** The key technical lessons are that 64-bit grid-stride partitioning correctly covers a large search space, direct multi-target lookup is practical for modest target counts, and system overhead shapes real GPU speedup. Our team used shared interfaces so CPU, GPU MD5, direct lookup and Bloom work could proceed in parallel. By December 7, we aim to integrate Bloom filtering with exact verification, compare it to Direct under identical conditions and finalize the report.

**中文要点：** 团队合作的重点是模块化接口、共享数据、独立测试；当前已经有 Direct baseline，但 Bloom 对比数据还没有，属于 final report 截止前必须补上的部分。

## Likely questions / 常见提问

**Q: Why is the full-process CUDA speedup much smaller than the kernel-only ratio?**
A: The complete program includes startup, CUDA context initialization, allocations, copies and synchronization. Our kernel event timer measures only active kernel intervals. We use the complete process time for fair CPU/GPU speedup.

**Q: Why use 64-bit indexing?**
A: The largest supported space, 62^7, exceeds a 32-bit integer range. The 64-bit index prevents overflow and avoids truncated ranges.

**Q: Why is OpenMP-4 not ideal 4×?**
A: Overheads and logical-to-physical CPU mapping can matter. Four logical CPU IDs were allocated, not four separately verified physical cores. We did not profile the limiting factor.

**Q: Why no Bloom-vs-Direct speedup number in the slides?**
A: Bloom lookup must be integrated with exact digest verification and benchmarked on the same node, inputs and timing scope. Those matched results are not yet part of the provided dataset.

**Q: Is MD5 appropriate for security applications?**
A: No. MD5 is a fast, obsolete hash for password storage. We use it only as a well-defined synthetic compute workload for the class.
