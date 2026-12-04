"""证据审计：盲标 20 场 train 访谈，判断文本误差里有多少属于"证据在、模型读错"。

  python scripts/analysis/evidence_audit.py sample     # 抽样，写 transcripts/Axx.txt、空白 labels.csv、key.csv（不打印 key）
  python scripts/analysis/evidence_audit.py report     # 标完后揭盲汇总

预先定死（标注前写好）
  抽样    只用 train，去掉 phq_total 与条目和不一致的场次。误差 = R4、fixed2、lr3e-5 三份 OOF 平均预测总分与真实总分之差。
          10 场 |误差| 最大；另 10 场取 |误差| 低于中位数、性别相同、真实总分最接近的。编号随机，标注表不含误差组/真实分/预测
  标注    每场 8 条目：evidence 0 没有 / 1 间接 / 2 直接；freq、contra、asr 0/1；score 0-3（看不出留空）
  错误条目  |模型条目期望分（三份平均） - 真实条目分| >= 1
  misread   evidence = 2 且 |标注分 - 真实| <= |模型 - 真实| - 0.5
  no_evid   evidence = 0 或 1
  mismatch  其余（evidence = 2，但标注分不比模型准或留空）
  判定    误差大组 misread 占错误条目的比例：>= 50% 做证据监督 SFT；<= 30% 停；之间再标 20 场，仍在之间则"未分辨"。
          区间按场次 bootstrap，只决定值不值得做，不作论文主结果
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import base_argparser, config_from_args, resolve  # noqa: E402
from src.labels import load_labels  # noqa: E402
from src.stage1.teacher import load_teacher  # noqa: E402
from src.stage1.whole import interview_lines  # noqa: E402

RUNS = ["q4_W", "full_R4_fixed2", "full_R4_lr3e-5"]
N = 10
COLS = ["id", "item", "evidence", "freq", "contra", "asr", "score"]


def model_items(cfg, sids):
    E = []
    for r in RUNS:
        t = load_teacher(resolve(f"outputs/{r}/stage1/teacher_oof.npz"))
        k = t["split"] == "train"
        E.append(pd.DataFrame(t["probs"][k] @ np.arange(4), index=t["sids"][k]).reindex(sids).to_numpy())
    return np.mean(E, 0)


def load(cfg):
    lab = load_labels(cfg)
    lab = lab[lab.split == "train"].set_index("sid").sort_index()
    Y = lab[[f"item{k}" for k in range(1, 9)]].to_numpy(float)
    lab = lab[Y.sum(1) == lab.phq_total.to_numpy(float)]
    return lab


def sample(cfg, out):
    if (out / "key.csv").exists():
        raise SystemExit(f"{out}/key.csv 已存在，不重抽")
    lab = load(cfg)
    sids = lab.index.to_numpy()
    e = np.abs(model_items(cfg, sids).sum(1) - lab.phq_total.to_numpy(float))
    hi = list(np.argsort(-e)[:N])
    pool = [i for i in range(len(sids)) if e[i] < np.median(e) and i not in hi]
    lo = []
    for i in hi:
        cand = [j for j in pool if lab.gender.iloc[j] == lab.gender.iloc[i]]
        j = min(cand, key=lambda j: (abs(lab.phq_total.iloc[j] - lab.phq_total.iloc[i]), e[j]))
        lo.append(j)
        pool.remove(j)
    rng = np.random.default_rng(20261202)
    order = rng.permutation(2 * N)
    rows = [(sids[i], g) for g, l in (("high", hi), ("low", lo)) for i in l]
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    key = []
    for n, o in enumerate(order, 1):
        sid, g = rows[o]
        key.append((f"A{n:02d}", int(sid), g))
        lines = interview_lines(cfg, int(sid))
        (out / "transcripts" / f"A{n:02d}.txt").write_text("\n".join(f"[{i}] {x}" for i, x in enumerate(lines, 1)))
    pd.DataFrame(key, columns=["id", "sid", "group"]).to_csv(out / "key.csv", index=False)
    (out / "key.csv").chmod(0o600)
    pd.DataFrame([(k[0], i, *[""] * 5) for k in key for i in range(1, 9)], columns=COLS).to_csv(out / "blank.csv", index=False)
    print("sampled", len(key), "->", out)


def report(cfg, out):
    a = pd.read_csv(out / "labels.csv")
    key = pd.read_csv(out / "key.csv").set_index("id")
    lab = load(cfg)
    assert len(a) == 8 * len(key) and not a.evidence.isna().any()
    sids = key.sid.to_numpy()
    M = pd.DataFrame(model_items(cfg, sids), index=key.index, columns=range(1, 9))
    Y = lab.loc[sids, [f"item{k}" for k in range(1, 9)]].set_axis(range(1, 9), axis=1).set_axis(key.index)
    a["y"] = [Y.loc[i, k] for i, k in zip(a.id, a["item"])]
    a["m"] = [M.loc[i, k] for i, k in zip(a.id, a["item"])]
    a["group"] = key.group.reindex(a.id).to_numpy()
    a["wrong"] = (a.m - a.y).abs() >= 1
    closer = (a.score - a.y).abs() <= (a.m - a.y).abs() - 0.5
    a["kind"] = np.where(a.evidence < 2, "no_evid", np.where(closer, "misread", "mismatch"))
    a.to_csv(out / "unblinded.csv", index=False)
    for g in ("high", "low"):
        w = a[(a.group == g) & a.wrong]
        print(g, "sessions", (key.group == g).sum(), "wrong items", len(w), w.kind.value_counts().to_dict())
    h = a[(a.group == "high") & a.wrong]
    ids = key.index[key.group == "high"].to_numpy()
    rng = np.random.default_rng(0)
    b = []
    for _ in range(5000):
        w = pd.concat([h[h.id == i] for i in rng.choice(ids, len(ids))])
        if len(w):
            b.append((w.kind == "misread").mean())
    p = (h.kind == "misread").mean()
    print(f"misread share (high) {p:.2f} CI {np.percentile(b, [2.5, 97.5]).round(2)} ->",
          "SFT" if p >= .5 else "stop" if p <= .3 else "annotate 20 more")
    print("\n条目级（全部 20 场）：MAE 模型 vs 标注（有分的条目），按证据等级")
    s = a[a.score.notna()]
    print(s.groupby(["group", "evidence"]).apply(
        lambda d: pd.Series({"n": len(d), "mae_model": (d.m - d.y).abs().mean(), "mae_annot": (d.score - d.y).abs().mean()}),
        include_groups=False).round(2))
    print("\nevidence level share by item:\n", a.pivot_table(index="item", columns="evidence", values="y", aggfunc="count", fill_value=0))
    t = a[a.score.notna()].groupby("id").agg(n=("score", "size"), s=("score", "sum"))
    full = t[t.n == 8]
    tot = Y.sum(1)
    for g in ("high", "low"):
        i = [x for x in full.index if key.group[x] == g]
        if i:
            print(g, "total MAE (all 8 scored)", len(i), "annot", round((full.s[i] - tot[i]).abs().mean(), 2),
                  "model", round((M.sum(1)[i] - tot[i]).abs().mean(), 2))


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("cmd", choices=["sample", "report"])
    ap.add_argument("--out", default="outputs/evidence_audit")
    args = ap.parse_args()
    cfg = config_from_args(args)
    {"sample": sample, "report": report}[args.cmd](cfg, resolve(args.out))


if __name__ == "__main__":
    main()
