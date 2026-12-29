"""运行时环境变量修正工具。"""

import os

# OpenMP / BLAS 线程相关变量：libgomp 只接受 >= 1 的整数
THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def sanitize_thread_env(default_threads: int = 1) -> None:
    """把非法（缺省 / 0 / 非整数）的线程环境变量修正为合法正整数。

    背景：AutoDL 等平台的 /etc/profile.d/autodl.env.sh 会注入
    OMP_NUM_THREADS=0、MKL_NUM_THREADS=0。libgomp 将 0 判为非法值，于是每个
    DataLoader worker 启动时都会打印
    "libgomp: Invalid value for environment variable OMP_NUM_THREADS"，
    并且回退到"占用当前可用全部 CPU 核"。多进程 DataLoader 叠加 OpenMP 线程
    会造成线程过度订阅（12 workers × N threads），数据加载被拖慢，表现为
    GPU 一直等 CPU。

    这里统一改为 default_threads（默认 1）：每个 worker 单线程解码/增强，
    进程数即并发度，既消掉告警也避免线程争抢。

    注意：必须在 import numpy / torch 之前调用，子进程（fork 出的 worker）
    才会继承到修正后的取值。
    """
    for key in THREAD_ENV_KEYS:
        value = os.environ.get(key)
        valid = False
        if value is not None:
            try:
                valid = int(str(value).strip()) >= 1
            except ValueError:
                valid = False
        if not valid:
            os.environ[key] = str(default_threads)
