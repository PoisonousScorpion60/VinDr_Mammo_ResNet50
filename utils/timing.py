import datetime
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def format_seconds(sec: float | None) -> str:
    """对齐 ViTPose (mmcv TextLoggerHook) 的时长格式：H:MM:SS 或 N days, H:MM:SS。"""
    if sec is None or not np.isfinite(sec):
        return "N/A"
    return str(datetime.timedelta(seconds=max(0, int(sec))))


class TrainingTimer:
    """按 ViTPose / MMCV TextLoggerHook 规则统计 eta、time、data_time。"""

    def __init__(self, total_epochs: int, log_interval: int = 10) -> None:
        self.total_epochs = total_epochs
        self.log_interval = log_interval
        self.start_time = time.perf_counter()

        # 全局累计（用于计算 eta）
        self.total_data_time = 0.0
        self.total_compute_time = 0.0
        self.total_iter_time = 0.0
        self.completed_iters = 0
        self.completed_epochs = 0

    def record_iter(self, iter_time: float, data_time: float, compute_time: float) -> None:
        self.completed_iters += 1
        self.total_iter_time += iter_time
        self.total_data_time += data_time
        self.total_compute_time += compute_time

    def get_eta_str(self, max_iters: int) -> str:
        if self.completed_iters <= 0:
            return "N/A"
        time_sec_avg = self.total_iter_time / self.completed_iters
        eta_sec = max(0.0, time_sec_avg * max(max_iters - self.completed_iters, 0))
        return format_seconds(eta_sec)

    def update(self, epoch: int, data_time: float, compute_time: float, epoch_elapsed: float) -> dict:
        self.completed_epochs = epoch
        rem_epochs = max(self.total_epochs - epoch, 0)
        total_elapsed = time.perf_counter() - self.start_time
        avg_epoch = total_elapsed / max(epoch, 1)

        return {
            "epoch_data_time": data_time,
            "epoch_compute_time": compute_time,
            "epoch_elapsed": epoch_elapsed,
            "data_elapsed": self.total_data_time,
            "data_eta": (self.total_data_time / max(epoch, 1)) * rem_epochs,
            "compute_elapsed": self.total_compute_time,
            "compute_eta": (self.total_compute_time / max(epoch, 1)) * rem_epochs,
            "total_elapsed": total_elapsed,
            "total_eta": avg_epoch * rem_epochs,
        }

    def save_summary(self, output_dir: Path, stopped_early: bool) -> dict:
        total_elapsed = time.perf_counter() - self.start_time
        avg_iter = self.total_iter_time / max(self.completed_iters, 1)
        avg_data = self.total_data_time / max(self.completed_iters, 1)
        summary = {
            "completed_epochs": self.completed_epochs,
            "target_epochs": self.total_epochs,
            "completed_iters": self.completed_iters,
            "stopped_early": stopped_early,
            "cpu_data_elapsed_sec": self.total_data_time,
            "gpu_compute_elapsed_sec": self.total_compute_time,
            "total_elapsed_sec": total_elapsed,
            "avg_epoch_sec": total_elapsed / max(self.completed_epochs, 1),
            "avg_iter_sec": avg_iter,
            "avg_data_time_sec": avg_data,
        }
        with open(output_dir / "timing_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary


def run_epoch_timed(
    model,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    scaler,
    train: bool = True,
    epoch: int | None = None,
    timer: TrainingTimer | None = None,
    log_interval: int | None = None,
):
    model.train(train)
    num_iters = len(loader)
    interval = log_interval or (timer.log_interval if timer is not None else 10)
    max_iters = (timer.total_epochs * num_iters) if timer is not None else num_iters

    total_loss, count = 0.0, 0
    all_labels, all_probs = [], []
    data_time_sum = 0.0
    compute_time_sum = 0.0
    stage_iter_time_sum = 0.0

    # 滑动窗口均值（对齐 mmcv 的 log_buffer）
    win_data_time = deque(maxlen=interval)
    win_iter_time = deque(maxlen=interval)
    win_loss = deque(maxlen=interval)

    sync_if_cuda(device)
    t_iter_start = time.perf_counter()

    for step, (images, labels, _) in enumerate(loader, start=1):
        sync_if_cuda(device)
        step_data_time = time.perf_counter() - t_iter_start

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(
                device_type=device.type,
                enabled=(scaler is not None and device.type == "cuda"),
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        sync_if_cuda(device)
        step_iter_time = time.perf_counter() - t_iter_start
        step_compute_time = max(0.0, step_iter_time - step_data_time)

        probs = torch.softmax(logits.detach(), dim=1)[:, 1]
        bs = labels.size(0)
        total_loss += loss.item() * bs
        count += bs
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_probs.extend(probs.detach().cpu().numpy().tolist())

        data_time_sum += step_data_time
        compute_time_sum += step_compute_time

        stage_iter_time_sum += step_iter_time

        if timer is not None:
            if train:
                timer.record_iter(step_iter_time, step_data_time, step_compute_time)

            win_data_time.append(step_data_time)
            win_iter_time.append(step_iter_time)
            win_loss.append(loss.item())

            if step % interval == 0 or step == num_iters:
                avg_time = sum(win_iter_time) / len(win_iter_time)
                avg_data_time = sum(win_data_time) / len(win_data_time)
                avg_loss = sum(win_loss) / len(win_loss)

                mem_str = ""
                if device.type == "cuda":
                    mem_mb = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                    mem_str = f"memory: {mem_mb}, "

                ep_label = epoch if epoch is not None else "?"
                if train:
                    eta_str = timer.get_eta_str(max_iters)
                    cur_lr = optimizer.param_groups[0]["lr"]
                    print(
                        f"Epoch [{ep_label}][{step}/{num_iters}]\t"
                        f"lr: {cur_lr:.3e}, eta: {eta_str}, "
                        f"time: {avg_time:.3f}, data_time: {avg_data_time:.3f}, "
                        f"{mem_str}loss: {avg_loss:.4f}"
                    )
                else:
                    val_avg = stage_iter_time_sum / step
                    val_eta_str = format_seconds(val_avg * max(num_iters - step, 0))
                    print(
                        f"Epoch(val) [{ep_label}][{step}/{num_iters}]\t"
                        f"eta: {val_eta_str}, "
                        f"time: {avg_time:.3f}, data_time: {avg_data_time:.3f}, "
                        f"{mem_str}loss: {avg_loss:.4f}"
                    )

        # 与 mmcv 一致：在完整 loop 末尾重置起点，使 time 与实际 wall-clock 匹配
        t_iter_start = time.perf_counter()

    avg_loss = total_loss / max(count, 1)
    timing = {"data_time": data_time_sum, "compute_time": compute_time_sum}
    return avg_loss, np.asarray(all_labels), np.asarray(all_probs), timing