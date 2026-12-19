"""Write the Maxwell kernel and a packed test set from a saved lop3_model.pt."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from lop3_net import MultiBranchLOP3Net, encode_thermometer, pack_bits_swar
from lop3_net.compiler import generate_cuda_source
from train import load_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=1024)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = MultiBranchLOP3Net(
        in_dim=cfg["in_dim"],
        num_classes=cfg["num_classes"],
        num_branches=cfg["num_branches"],
        k_in=cfg["k_in"],
        width=cfg["width"],
        depth=cfg["depth"],
        votes_per_class=cfg["votes_per_class"],
        direct_input=cfg["direct_input"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, _, x_te, y_te, _ = load_dataset(cfg["dataset"], data_root=str(args.out_dir / "data"))
    n = min(args.limit, x_te.shape[0])
    x_bin = encode_thermometer(x_te[:n], tuple(cfg["thresholds"]))
    with torch.no_grad():
        votes = model.forward_discrete_votes(x_bin.to(torch.uint8))
        pred = votes.argmax(1).to(torch.uint8).numpy()
    packed, _ = pack_bits_swar(x_bin.numpy().astype(np.uint8))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"lop3_{cfg['dataset']}"
    cu = generate_cuda_source(model, kernel_prefix=prefix)
    (args.out_dir / f"{prefix}.cu").write_text(cu)
    packed.astype(np.uint32).tofile(args.out_dir / "x_packed.bin")
    pred.astype(np.uint8).tofile(args.out_dir / "pred_ref.bin")
    meta = args.out_dir / "meta.txt"
    meta.write_text(
        "\n".join(
            [
                f"prefix={prefix}",
                f"in_dim={model.in_dim}",
                f"num_classes={model.num_classes}",
                f"num_samples={n}",
                f"packed_shape={'x'.join(str(s) for s in packed.shape)}",
                f"total_gates={model.total_gates()}",
            ]
        )
        + "\n"
    )
    print(f"wrote {prefix}.cu gates={model.total_gates()} samples={n} packed={packed.shape}")


if __name__ == "__main__":
    main()
