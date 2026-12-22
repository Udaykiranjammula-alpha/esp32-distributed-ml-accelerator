"""Read a serial log from stdin. Emit only reviewed numeric fields."""
import json, math, statistics, sys
from collections import Counter

def summarize(lines, warmup=10):
    rows, counts = [], Counter()
    previous = 0
    for line in lines:
        if not line.startswith("trial,"):
            continue
        _, seq, status, *fields = line.strip().split(",")
        seq = int(seq)
        if seq != previous + 1:
            raise ValueError("Missing or duplicated trial. Capture from reset.")
        previous = seq
        if seq <= warmup:
            continue
        if status not in ("ok", "timeout", "send_error", "mismatch"):
            raise ValueError(status)
        counts[status] += 1
        if status == "ok":
            local, total, wait, worker = map(int, fields)
            if min(local,total,wait,worker)<0 or total<wait:
                raise ValueError("Invalid timing")
            rows.append(dict(sequence=seq,local=local,total=total,wait=wait,worker=worker))
    report = dict(unit="us",counts=dict(counts),samples=rows)
    for key in ("local","total"):
        if rows:
            values=sorted(row[key] for row in rows)
            report[key]=dict(median=statistics.median(values),p95=values[math.ceil(len(values)*.95)-1])
    return report

if __name__ == "__main__":
    print(json.dumps(summarize(sys.stdin)))
