#!/usr/bin/env python3
"""
classify.py - classify TLS flows in a pcap/pcapng with the CNN trained on CESNET-TLS-Year22.

Usage:
    python classify.py capture.pcapng
    python classify.py capture.pcapng --model tls_cnn_test.pt --out results.csv --min-conf 0.5
    python classify.py capture.pcapng --device cpu


  * Size = TCP payload length in bytes.
  * Inter-packet time = milliseconds since the previous counted packet (0 for the first).
  * Direction = +1 for packets from the endpoint that sent the first data packet, -1 otherwise. 
  * The model was trained on 30-packet flows, so longer flows are truncated to 30 packets. Shorter flows are zero-padded
"""
import argparse
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import glob
import os

N_PACKETS = 30


# --------------------------------------------------------------------------- model
class TLSNet(nn.Module):
    """Must be identical to the architecture used in training."""

    def __init__(self, n_classes, in_ch=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_ch, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def get_app_from_appid(idx, classes, apps):
    return apps[idx] if 0 <= idx < len(classes) else "unknown"


# --------------------------------------------------------------------------- pcap -> PPI
def pcap_to_ppi(path, n=N_PACKETS, require_tls=True):
    """Group TCP packets into flows and build a (3, n) array per flow:
    row 0 = inter-packet time (ms), row 1 = direction (+1/-1), row 2 = payload size (bytes).
    Returns {flow_key: {"ppi": ndarray, "packets": int, "bytes": int}}."""
    from scapy.all import PcapReader, IP, IPv6, TCP

    flows = {}
    first_src = {}
    is_tls = {}
    totals = defaultdict(lambda: [0, 0])  # key -> [packets, bytes]

    try:
        reader = PcapReader(path)
    except Exception as e:
        sys.exit(f"Could not open {path}: {e}\n"
                 "Try converting it first if it is a pcapng:  editcap -F pcap input.pcapng output.pcap")

    n_total = 0
    try:
        for pkt in reader:
            n_total += 1
            if TCP not in pkt:
                continue
            ip = pkt[IP] if IP in pkt else (pkt[IPv6] if IPv6 in pkt else None)
            if ip is None:
                continue
            payload = bytes(pkt[TCP].payload)
            if not payload:
                continue  # skip empty ACKs

            a = (ip.src, pkt[TCP].sport)
            b = (ip.dst, pkt[TCP].dport)
            key = tuple(sorted([a, b]))

            if key not in first_src:  # first data packet of this flow
                first_src[key] = a
                # TLS record: content type 0x16 (handshake), version major byte 0x03
                is_tls[key] = len(payload) >= 2 and payload[0] == 0x16 and payload[1] == 0x03
                flows[key] = []

            totals[key][0] += 1
            totals[key][1] += len(payload)

            if len(flows[key]) < n:
                d = 1 if a == first_src[key] else -1
                flows[key].append((float(pkt.time), d, len(payload)))
    except Exception as e:
        print(f"Warning: stopped reading after {n_total} packets: {e}", file=sys.stderr)
    finally:
        reader.close()

    print(f"Read {n_total} packets, {len(flows)} TCP flows with payload.", file=sys.stderr)

    out = {}
    for key, pk in flows.items():
        if require_tls and not is_tls.get(key, False):
            continue
        ts = np.array([p[0] for p in pk])
        ipt = np.diff(ts, prepend=ts[0]) * 1000.0  # ms
        x = np.zeros((3, n), np.float32)
        x[0, :len(pk)] = ipt
        x[1, :len(pk)] = [p[1] for p in pk]
        x[2, :len(pk)] = [p[2] for p in pk]
        out[key] = {"ppi": x, "packets": totals[key][0], "bytes": totals[key][1]}
    return out


# --------------------------------------------------------------------------- helpers
def pick_device(requested):
    #if requested != "auto":
    #    return requested
    #if hasattr(torch, "xpu") and torch.xpu.is_available():
    #    return "xpu"
    #if torch.cuda.is_available():
    #    return "cuda"
    return "cpu"

def resource_path(relative_path): #Screw pyinstaller, this is a hack to get the path to the model file when running as a single-file executable
    base_path = getattr(sys, "_MEIPASS", os.path.abspath("."))
    return os.path.join(base_path, relative_path)

def to_numpy(v):
    return v.numpy() if torch.is_tensor(v) else np.asarray(v)


def load_checkpoint(path):
    try:
        return torch.load(path)  # safe default (weights_only=True)
    except Exception:
        print("Safe load failed; retrying with weights_only=False "
              "(only do this for checkpoints you created yourself).", file=sys.stderr)
        return torch.load(path, weights_only=False)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Classify TLS flows in a pcap/pcapng.")
    ap.add_argument("pcap", help="input capture (.pcap or .pcapng)")
    ap.add_argument("--model", default="tls_cnn.pt", help="checkpoint file (default: %(default)s)")
    ap.add_argument("--out", help="write per-flow results to this file (.csv or .json)")
    ap.add_argument("--device", default="auto", help="auto | xpu | cuda | cpu (default: auto)")
    ap.add_argument("--min-conf", type=float, default=0.0,
                    help="flows below this confidence are labelled 'low-confidence'")
    ap.add_argument("--no-tls-filter", action="store_true",
                    help="classify all TCP flows, not only those starting with a TLS record")
    ap.add_argument("--batch-size", type=int, default=2048)
    args = ap.parse_args()

    flows = pcap_to_ppi(args.pcap, require_tls=not args.no_tls_filter)
    if not flows:
        sys.exit("No usable flows found. The capture may be IPv6-only without TCP, mostly QUIC/UDP, "
                 "contain no TLS handshakes, or use an encapsulation Scapy can't decode. "
                 "Try --no-tls-filter, or convert with: editcap -F pcap input.pcapng output.pcap")
    
    #Get the classes from servicemap.csv in the dataset folder (CESNET-TLS-Year22)
    csv_spot = resource_path("servicemap.csv")
    #for path in sorted(glob.glob("**/servicemap.csv", recursive=True)):
    for path in sorted(glob.glob(csv_spot)):
        apps = sorted(pd.read_csv(path)["Service"].unique())
        print(f"File: {path} (Total services: {len(apps)})")

    model_spot = resource_path(args.model)

    ckpt = load_checkpoint(model_spot)
    classes = [str(c) for c in ckpt["classes"]]
    mean, std = to_numpy(ckpt["mean"]), to_numpy(ckpt["std"])

    dev = pick_device(args.device)
    print(f"Device: {dev}", file=sys.stderr)
    model = TLSNet(len(classes)).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    keys = list(flows)
    x = np.stack([flows[k]["ppi"] for k in keys])
    x[:, 0] = np.log1p(np.abs(x[:, 0]))  # time  (same as training)
    x[:, 2] = np.log1p(np.abs(x[:, 2]))  # size  (same as training)
    x = ((x - mean) / std).astype(np.float32)

    probs = []
    with torch.no_grad():
        for i in range(0, len(x), args.batch_size):
            batch = torch.from_numpy(x[i:i + args.batch_size]).to(dev)
            probs.append(model(batch).softmax(1).cpu())
    probs = torch.cat(probs)
    k = min(2, len(classes))
    conf, idx = probs.topk(k, dim=1)

    rows = []
    for key, c, i in zip(keys, conf, idx):
        best = classes[int(i[0])]
        rows.append({
            "client": f"{key[0][0]}:{key[0][1]}",
            "server": f"{key[1][0]}:{key[1][1]}",
            "packets": flows[key]["packets"],
            "bytes": flows[key]["bytes"],
            "app": best if float(c[0]) >= args.min_conf else "low-confidence",
            "appname": get_app_from_appid(int(i[0]), classes, apps) if float(c[0]) >= args.min_conf else "low-confidence",
            "confidence": round(float(c[0]), 3),
            "runner_up": classes[int(i[1])] if k > 1 else "",
            "runner_up_conf": round(float(c[1]), 3) if k > 1 else 0.0,
        })
    df = pd.DataFrame(rows).sort_values("confidence", ascending=False)

    pd.set_option("display.width", 200)
    print("\n=== Per-flow results ===")
    print(df.to_string(index=False))

    print("\n=== Summary by app ===")
    summary = (df.groupby("app")
                 .agg(flows=("app", "size"), bytes=("bytes", "sum"), avg_conf=("confidence", "mean"), app_name=("appname", "first"))
                 .sort_values("flows", ascending=False))
    summary["avg_conf"] = summary["avg_conf"].round(3)
    print(summary.to_string())

    if args.out:
        if args.out.endswith(".json"):
            df.to_json(args.out, orient="records", indent=2)
        else:
            df.to_csv(args.out, index=False)
        print(f"\nSaved {len(df)} rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()