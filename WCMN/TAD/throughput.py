# python imports
import argparse
import os
import time
import datetime
from pprint import pprint

# torch imports
import torch
import torch.nn as nn
import torch.utils.data

# for visualization
from torch.utils.tensorboard import SummaryWriter

# our code
from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import (
    train_one_epoch, valid_one_epoch, ANETdetection,
    save_checkpoint, make_optimizer, make_scheduler,
    fix_random_seed, ModelEma
)

# ===========================
# Timing / Throughput helpers
# ===========================
import numpy as np


def sync_cuda():
    """Synchronize CUDA to make timing accurate."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def move_to_cuda(obj):
    """Recursively move tensors in dict/list/tuple to CUDA."""
    if torch.is_tensor(obj):
        return obj.cuda(non_blocking=True)
    if isinstance(obj, dict):
        return {k: move_to_cuda(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to_cuda(v) for v in obj)
    return obj


@torch.no_grad()
def measure_forward_only_throughput(model, loader, warmup=10, iters=50):
    """
    Measure forward-only throughput (samples/sec) and latency stats.
    This tries:
      1) model(sample_dict)
      2) model(feats_tensor)

    loader item in your case: list(len=1) -> [ dict(...) ].
    """
    model.eval()
    real_model = model.module if isinstance(model, nn.DataParallel) else model

    times = []
    num_samples = 0

    it = iter(loader)

    # Warmup
    for _ in range(warmup):
        batch = next(it)
        sample = batch[0] if isinstance(batch, list) else batch
        sample = move_to_cuda(sample)

        sync_cuda()
        _ = real_model(sample)  # 只允许 dict 输入

    # Measure
    for _ in range(iters):
        batch = next(it)
        sample = batch[0] if isinstance(batch, list) else batch
        sample = move_to_cuda(sample)

        sync_cuda()
        t0 = time.time()

        try:
            _ = real_model(sample)
        except Exception:
            feats = sample["feats"]
            _ = real_model(feats)

        sync_cuda()
        t1 = time.time()

        times.append(t1 - t0)
        num_samples += 1

    times = np.array(times, dtype=np.float64)
    total_time = float(times.sum())

    stats = {
        "samples": int(num_samples),
        "total_time_s": total_time,
        "throughput_samples_per_s": (num_samples / total_time) if total_time > 0 else float("nan"),
        "latency_ms_mean": float(times.mean() * 1000.0),
        "latency_ms_p50": float(np.percentile(times, 50) * 1000.0),
        "latency_ms_p90": float(np.percentile(times, 90) * 1000.0),
    }
    return stats


def main(args):
    """main function that handles training / inference"""

    # =========================
    # 1. setup parameters/folders
    # =========================
    args.start_epoch = 0
    if os.path.isfile(args.config):
        cfg = load_config(args.config)
    else:
        raise ValueError("Config file does not exist.")
    pprint(cfg)

    if not os.path.exists(cfg["output_folder"]):
        os.makedirs(cfg["output_folder"])

    cfg_filename = os.path.basename(args.config).replace(".yaml", "")
    if len(args.output) == 0:
        ts = datetime.datetime.fromtimestamp(int(time.time()))
        ckpt_folder = os.path.join(cfg["output_folder"], cfg_filename + "_" + str(ts))
    else:
        ckpt_folder = os.path.join(
            cfg["output_folder"],
            cfg_filename
            + "_"
            + str(args.output)
            + "_"
            + str(cfg["loader"]["batch_size"])
            + "_"
            + str(cfg["opt"]["learning_rate"]),
        )
    if not os.path.exists(ckpt_folder):
        os.mkdir(ckpt_folder)

    tb_writer = SummaryWriter(os.path.join(ckpt_folder, "logs"))

    # fix seeds
    rng_generator = fix_random_seed(cfg["init_rand_seed"], include_cuda=True)

    # re-scale learning rate / # workers based on #GPUs
    cfg["opt"]["learning_rate"] *= len(cfg["devices"])
    cfg["loader"]["num_workers"] *= len(cfg["devices"])

    # =========================
    # 2. dataset / dataloader
    # =========================
    train_dataset = make_dataset(cfg["dataset_name"], True, cfg["train_split"], **cfg["dataset"])
    train_db_vars = train_dataset.get_attributes()
    cfg["model"]["train_cfg"]["head_empty_cls"] = train_db_vars["empty_label_ids"]

    train_loader = make_data_loader(train_dataset, True, rng_generator, **cfg["loader"])

    # =========================
    # 3. model/optim/sched
    # =========================
    model = make_meta_arch(cfg["model_name"], **cfg["model"])
    model = nn.DataParallel(model, device_ids=cfg["devices"])

    optimizer = make_optimizer(model, cfg["opt"])
    num_iters_per_epoch = len(train_loader)
    scheduler = make_scheduler(optimizer, cfg["opt"], num_iters_per_epoch)

    print("Using model EMA ...")
    model_ema = ModelEma(model)

    # =========================
    # 4. Resume (optional)
    # =========================
    if args.resume:
        if os.path.isfile(args.resume):
            checkpoint = torch.load(
                args.resume,
                map_location=lambda storage, loc: storage.cuda(cfg["devices"][0]),
            )
            args.start_epoch = checkpoint["epoch"] + 1
            model.load_state_dict(checkpoint["state_dict"])
            model_ema.module.load_state_dict(checkpoint["state_dict_ema"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            print("=> loaded checkpoint '{:s}' (epoch {:d})".format(args.resume, checkpoint["epoch"]))
            del checkpoint
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            return

    # save current config
    with open(os.path.join(ckpt_folder, "config.txt"), "w") as fid:
        pprint(cfg, stream=fid)
        fid.flush()

    print("\nStart training model {:s} ...".format(cfg["model_name"]))

    max_epochs = cfg["opt"].get("early_stop_epochs", cfg["opt"]["epochs"] + cfg["opt"]["warmup_epochs"])

    # =========================
    # 5. val dataset/loader
    # =========================
    val_dataset = make_dataset(cfg["dataset_name"], False, cfg["val_split"], **cfg["dataset"])
    val_loader = make_data_loader(val_dataset, False, None, 1, cfg["loader"]["num_workers"])

    # =========================
    # 6. training loop
    # =========================
    for epoch in range(args.start_epoch, max_epochs):
        # ---- training time (epoch-level) ----
        sync_cuda()
        t0 = time.time()

        train_one_epoch(
            train_loader,
            model,
            optimizer,
            scheduler,
            epoch,
            model_ema=model_ema,
            clip_grad_l2norm=cfg["train_cfg"]["clip_grad_l2norm"],
            tb_writer=tb_writer,
            print_freq=args.print_freq,
        )

        sync_cuda()
        t1 = time.time()

        epoch_time = t1 - t0
        iters = len(train_loader)
        sec_per_iter = epoch_time / max(iters, 1)
        print(
            f"[TrainTime] epoch={epoch}  epoch_time={epoch_time:.2f}s  "
            f"sec/iter={sec_per_iter:.4f}s  iter/s={1.0/sec_per_iter:.2f}"
        )

        # ---- evaluation & inference timing ----
        if epoch >= 5:
            # build eval model from EMA
            model_eval = make_meta_arch(cfg["model_name"], **cfg["model"])
            model_eval = nn.DataParallel(model_eval, device_ids=cfg["devices"])
            model_eval.load_state_dict(model_ema.module.state_dict())

            # evaluator
            val_db_vars = val_dataset.get_attributes()
            det_eval = ANETdetection(
                val_dataset.json_file,
                val_dataset.split[0],
                tiou_thresholds=val_db_vars["tiou_thresholds"],
            )

            # (A) end-to-end inference time (includes postprocess + evaluator)
            print("\nStart testing model {:s} ...".format(cfg["model_name"]))
            sync_cuda()
            t2 = time.time()

            mAP = valid_one_epoch(
                val_loader,
                model_eval,
                -1,
                evaluator=det_eval,
                output_file=None,
                ext_score_file=cfg["test_cfg"]["ext_score_file"],
                tb_writer=None,
                print_freq=999999,
            )

            sync_cuda()
            t3 = time.time()

            total_eval_time = t3 - t2
            num_videos = len(val_loader)  # bs=1
            e2e_videos_per_s = num_videos / total_eval_time if total_eval_time > 0 else float("nan")

            print(f"[Eval] epoch={epoch}  mAP={mAP:.5f}")
            print(
                f"[InferTime-E2E] total={total_eval_time:.2f}s  "
                f"ms/video={1000*total_eval_time/num_videos:.2f}  "
                f"videos/sec={e2e_videos_per_s:.2f}"
            )

            # (B) forward-only throughput (tries to avoid evaluator; may still hit decode depending on forward())
            try:
                stat = measure_forward_only_throughput(model_eval, val_loader, warmup=10, iters=50)
                print(
                    "[Throughput-ForwardOnly] "
                    f"{stat['throughput_samples_per_s']:.2f} samples/sec  "
                    f"(lat mean={stat['latency_ms_mean']:.2f}ms, "
                    f"p50={stat['latency_ms_p50']:.2f}ms, p90={stat['latency_ms_p90']:.2f}ms)"
                )
            except Exception as e:
                print("[Throughput-ForwardOnly] failed:", str(e))

            # ---- checkpoint save ----
            save_states = {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "scheduler": scheduler.state_dict(),
                "optimizer": optimizer.state_dict(),
                "state_dict_ema": model_ema.module.state_dict(),
            }

            save_checkpoint(
                save_states,
                False,
                file_folder=ckpt_folder,
                file_name="epoch_{:03d}_{:.5f}.pth.tar".format(epoch, mAP),
            )

    tb_writer.close()
    print("All done!")
    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a point-based transformer for action localization")
    parser.add_argument("config", metavar="DIR", help="path to a config file")
    parser.add_argument("-p", "--print-freq", default=10, type=int, help="print frequency (default: 10 iterations)")
    parser.add_argument("-c", "--ckpt-freq", default=5, type=int, help="checkpoint frequency (default: every 5 epochs)")
    parser.add_argument("--output", default="", type=str, help="name of exp folder (default: none)")
    parser.add_argument("--resume", default="", type=str, metavar="PATH", help="path to a checkpoint (default: none)")
    args = parser.parse_args()
    main(args)
