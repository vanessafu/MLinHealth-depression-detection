"""G：间接严重度表示（功能受损 / 抑郁认知 / 情绪困扰）相对文本总分 T 和零样本条目和 Z 的增量。只推理，不训练，不碰 test。

  python scripts/analysis/indirect_severity.py score --config config/qwen4b/W.yaml   # GPU：打分，写 scores.csv（不读标签）
  python scripts/analysis/indirect_severity.py gate0 ...                             # 不看标签的关卡
  python scripts/analysis/indirect_severity.py plant ...                             # 在 [T, Z] 残差上植入信号，看检出率
  python scripts/analysis/indirect_severity.py test  ...                             # 主检验，只跑一次

预先定死（跑之前写好，不按结果改）
  输入    compressed 整场转写（<= 4000 词），Qwen3-4B，读 0-3 的 logits 期望值；每维 2 个改写，各自独立提问，取平均
  聚合    G_F = mean(G1..G3)，G_C = mean(G4..G6)，G_E = G7，G = mean(G_F, G_C, G_E)；不学权重
  关卡 0  任一维 sd < 0.1 -> 停；两个改写的 G 之间 r < 0.80 -> 停；T、Z 交叉验证预测 G 的 R2 > 0.90 -> 停
  关卡 1  r(G, Y | 折哑变量, T, Z)，T = R4、fixed2、lr3e-5 的 OOF 总分平均，Z = compressed 零样本条目和；
          Freedman-Lane 置换 5000 次双侧 p < 0.05；加性别、访谈员类型、受访者词数后同号且 p < 0.05；dev 偏相关同号
  关卡 2  [1, T, Z, G] 对 [1, T, Z] 折内交叉拟合融合：train dCCC >= 0.02 且 dev dCCC >= 0
  描述    三个领域分、七维、等权七维均值、7 维 Ridge、G 对 T 单独的偏相关；不参与判断
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import base_argparser, config_from_args, resolve  # noqa: E402
from src.evaluation.metrics import ccc  # noqa: E402
from src.labels import load_labels  # noqa: E402
from src.splits import load_folds  # noqa: E402
from src.stage1.teacher import load_teacher  # noqa: E402
from src.stage1.whole import INTRO, cap_words, interview_lines  # noqa: E402

RULE = ("Judge the participant's current state (the past few weeks). Do not rate past problems that have since "
        "resolved, and do not rate how bad the objective circumstances are. 0 = no sign, 1 = mild, 2 = moderate, "
        "3 = severe. If the interview gives no indication, answer 0. Answer with a single digit 0-3.")
TEMPLATES = ["Based on the whole interview, rate how much the participant shows the following: {d}. " + RULE,
             "Read the interview as a whole. To what degree is this present in the participant: {d}? " + RULE]
DIMS = {"G1": ["difficulty carrying out work, study or everyday tasks", "impaired functioning at work, at school or in daily life"],
        "G2": ["difficulty relating to and getting along with other people", "strained or impaired relationships with others"],
        "G3": ["reduced social participation and fewer everyday activities", "withdrawal from social life and usual activities"],
        "G4": ["a negative view of oneself, self-criticism or feelings of worthlessness", "negative self-evaluation, self-blame or self-rejection"],
        "G5": ["seeing one's life and surroundings as hostile, unfair or unrewarding", "a bleak, resentful or unrewarding view of the world around them"],
        "G6": ["hopelessness or no positive expectation of the future", "a pessimistic outlook, expecting little good to come"],
        "G7": ["persistent emotional distress that is hard to relieve", "ongoing psychological distress that does not ease"]}
RUNS = ["q4_W", "full_R4_fixed2", "full_R4_lr3e-5"]


def sessions(cfg):
    lab = load_labels(cfg)
    return lab[lab.split.isin(["train", "dev"])].sort_values("sid")


def score(cfg, out):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mc = cfg.stage1.model
    tok = AutoTokenizer.from_pretrained(mc.base)
    model = AutoModelForCausalLM.from_pretrained(mc.base, torch_dtype=torch.bfloat16,
                                                 attn_implementation=mc.attn_implementation).to("cuda").eval()
    head = model.get_output_embeddings().weight
    ids = [tok.encode(str(x), add_special_tokens=False) for x in range(4)]
    assert all(len(i) == 1 for i in ids)
    ids = torch.tensor([i[0] for i in ids], device="cuda")
    rows = []
    for sid, split in tqdm(list(zip(*sessions(cfg)[["sid", "split"]].to_numpy().T))):
        lines = cap_words(interview_lines(cfg, int(sid)), cfg.stage1.whole.max_words)
        text = "\n".join(lines)
        r = {"sid": int(sid), "split": split,
             "p_words": sum(len(x.split()) for x in lines if x.startswith("Participant:"))}
        for k, ds in DIMS.items():
            for v, d in enumerate(ds):
                q = TEMPLATES[v].format(d=d)
                msg = tok.apply_chat_template([{"role": "user", "content": INTRO + text + "\n\n" + q}], tokenize=False,
                                              add_generation_prompt=True)
                enc = tok(msg, return_tensors="pt", add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    h = model.model(**enc).last_hidden_state[:, -1, :]
                    p = (h @ head[ids].T).float().softmax(-1)[0].cpu().numpy()
                r[f"{k}_v{v}"] = float(p @ np.arange(4))
        rows.append(r)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    print(f"{len(rows)} sessions -> {out / 'scores.csv'}")


def aggregate(X):
    d = {k: X[k] for k in DIMS}
    f, c = (d["G1"] + d["G2"] + d["G3"]) / 3, (d["G4"] + d["G5"] + d["G6"]) / 3
    return {"G_F": f, "G_C": c, "G_E": d["G7"], "G": (f + c + d["G7"]) / 3, "G_flat7": sum(d.values()) / 7, **d}


def features(cfg, out):
    S = pd.read_csv(out / "scores.csv").set_index("sid")
    A = [aggregate({k: S[f"{k}_v{v}"] for k in DIMS}) for v in (0, 1)]
    M = aggregate({k: (S[f"{k}_v0"] + S[f"{k}_v1"]) / 2 for k in DIMS})
    T = []
    for r in RUNS:
        t = load_teacher(resolve(f"outputs/{r}/stage1/teacher_oof.npz"))
        T.append(pd.Series((t["probs"] @ np.arange(4)).sum(1), t["sids"]).reindex(S.index))
    Z = pd.read_csv(resolve("outputs/full_zeroshot/compressed.csv")).set_index("sid").items_sum.reindex(S.index)
    F = pd.DataFrame(M).assign(T=sum(T) / len(T), Z=Z, p_words=S.p_words, split=S.split)
    assert not F[["T", "Z", "G"]].isna().any().any()
    return F, A


def cv_r2(X, y, g):
    p = np.zeros(len(y))
    for k in np.unique(g):
        a = g != k
        D = np.column_stack([np.ones(a.sum()), X[a]])
        p[~a] = np.column_stack([np.ones((~a).sum()), X[~a]]) @ np.linalg.lstsq(D, y[a], rcond=None)[0]
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def gate0(cfg, out):
    F, A = features(cfg, out)
    sd = F[list(DIMS)].std()
    r = float(np.corrcoef(A[0]["G"], A[1]["G"])[0, 1])
    rd = {k: round(float(np.corrcoef(A[0][k], A[1][k])[0, 1]), 2) for k in DIMS}
    tr = F[F.split == "train"]
    fold = load_folds(cfg).set_index("sid").fold.reindex(tr.index).to_numpy()
    r2 = cv_r2(tr[["T", "Z"]].to_numpy(float), tr.G.to_numpy(float), fold)
    dv = F[F.split == "dev"]
    D = np.column_stack([np.ones(len(tr)), tr[["T", "Z"]]])
    b = np.linalg.lstsq(D, tr.G.to_numpy(float), rcond=None)[0]
    p = np.column_stack([np.ones(len(dv)), dv[["T", "Z"]]]) @ b
    r2d = float(1 - ((dv.G - p) ** 2).sum() / ((dv.G - dv.G.mean()) ** 2).sum())
    C = np.corrcoef(F[list(DIMS)].T.to_numpy(float))
    print("dim mean / sd:", {k: (round(float(F[k].mean()), 2), round(float(sd[k]), 2)) for k in DIMS})
    print("paraphrase r: G", round(r, 3), rd)
    print("mean inter-dim r", round(float(C[np.triu_indices(7, 1)].mean()), 2), "| r(G,T)", round(float(np.corrcoef(F.G, F["T"])[0, 1]), 3),
          "r(G,Z)", round(float(np.corrcoef(F.G, F.Z)[0, 1]), 3), "r(G,words)", round(float(np.corrcoef(F.G, F.p_words)[0, 1]), 3))
    print("R2(G ~ T, Z): train CV", round(r2, 3), "dev", round(r2d, 3))
    g = {"sd>=0.1": bool((sd >= 0.1).all()), "paraphrase_r>=0.80": r >= 0.80, "R2<=0.90": r2 <= 0.90}
    print("gate0", g, "PASS" if all(g.values()) else "STOP")
    json.dump({**g, "pass": bool(all(g.values()))}, open(out / "gate0.json", "w"))


def resid(Z, v):
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def perm_test(s, y, Z, n=5000, seed=0):
    a, b = resid(Z, s), resid(Z, y)
    Q, _ = np.linalg.qr(Z)
    na = np.linalg.norm(a)
    r = lambda u: float(a @ u / (na * np.linalg.norm(u) + 1e-12))  # noqa: E731
    obs = r(b)
    rng = np.random.default_rng(seed)
    nl = np.empty(n)
    for i in range(n):
        u = rng.permutation(b)
        nl[i] = r(u - Q @ (Q.T @ u))
    return obs, float((1 + (np.abs(nl) >= abs(obs)).sum()) / (1 + n))


def design(cfg, F, split, cov=False, y=None, with_z=True):
    k = F.split == split
    d = F[k]
    lab = load_labels(cfg).set_index("sid").reindex(d.index)
    if split == "train":
        f = load_folds(cfg).set_index("sid").fold.reindex(d.index).to_numpy()
        cols = [(f == j).astype(float) for j in np.unique(f)]
    else:
        f, cols = None, [np.ones(len(d))]
    cols.append(d["T"].to_numpy(float))
    if with_z:
        cols.append(d.Z.to_numpy(float))
    if cov:
        cols += [(lab.gender.str.strip() == "male").to_numpy(float), (lab["mode"] == "ai").to_numpy(float), d.p_words.to_numpy(float)]
    return d, np.column_stack(cols), lab.phq_total.to_numpy(float), f


def fuse(d, y, f, cols):
    def X(q, c):
        return np.column_stack([np.ones(len(q)), q[c].to_numpy(float)])
    out = np.zeros(len(y))
    for k in np.unique(f):
        a = f != k
        out[~a] = X(d[~a], cols) @ np.linalg.lstsq(X(d[a], cols), y[a], rcond=None)[0]
    return np.clip(out, 0, 24)


def fit_apply(d0, y0, d1, cols):
    X = lambda q: np.column_stack([np.ones(len(q)), q[cols].to_numpy(float)])  # noqa: E731
    return np.clip(X(d1) @ np.linalg.lstsq(X(d0), y0, rcond=None)[0], 0, 24)


def boot(y, p, q, n=2000):
    rng = np.random.default_rng(0)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(ccc(y[i], q[i]) - ccc(y[i], p[i]))
    return {"dCCC": float(ccc(y, q) - ccc(y, p)), "ci": [float(x) for x in np.percentile(v, [2.5, 97.5])]}


def plant(cfg, out):
    F, _ = features(cfg, out)
    d, Z, y, f = design(cfg, F, "train")
    e = resid(Z, y)
    e /= e.std()
    rng = np.random.default_rng(1)
    for rho in (0, .15, .25, .35):
        hit, g = 0, []
        for _ in range(200):
            s = rho * e + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(y))
            hit += perm_test(s, y, Z, 400, seed=int(rng.integers(1 << 30)))[1] < .05
            q = d.assign(S=s)
            g.append(ccc(y, fuse(q, y, f, ["T", "Z", "S"])) - ccc(y, fuse(q, y, f, ["T", "Z"])))
        print(f"rho {rho}: detected p<.05 {hit / 200:.2f}  mean dCCC {np.mean(g):+.4f}", flush=True)


def test(cfg, out):
    if not json.load(open(out / "gate0.json"))["pass"]:
        raise SystemExit("gate0 not passed")
    if (out / "result.json").exists():
        raise SystemExit("已跑过，主检验只跑一次")
    F, _ = features(cfg, out)
    d, Z, y, f = design(cfg, F, "train")
    dd, Zd, yd, _ = design(cfg, F, "dev")
    _, Zc, _, _ = design(cfg, F, "train", cov=True)
    _, Zt, _, _ = design(cfg, F, "train", with_z=False)
    _, Ztd, _, _ = design(cfg, F, "dev", with_z=False)
    pr = lambda s, yy, ZZ: perm_test(s, yy, ZZ, 1)[0]  # noqa: E731
    g, gd = d.G.to_numpy(float), dd.G.to_numpy(float)
    r, p = perm_test(g, y, Z)
    rc, pc = perm_test(g, y, Zc)
    rd = pr(gd, yd, Zd)
    b, m = fuse(d, y, f, ["T", "Z"]), fuse(d, y, f, ["T", "Z", "G"])
    bd, md = fit_apply(d, y, dd, ["T", "Z"]), fit_apply(d, y, dd, ["T", "Z", "G"])
    tr, dv = boot(y, b, m), boot(yd, bd, md)
    tb = ccc(y, fuse(d, y, f, ["T"]))
    G1 = {"p<0.05": p < .05, "cov_same_sign_p<0.05": rc * r > 0 and pc < .05, "dev_same_sign": rd * r > 0}
    G2 = {"train_dCCC>=0.02": tr["dCCC"] >= .02, "dev_dCCC>=0": dv["dCCC"] >= 0}
    res = {"n_train": len(y), "n_dev": len(yd), "r_raw_train": float(np.corrcoef(g, y)[0, 1]), "r_raw_dev": float(np.corrcoef(gd, yd)[0, 1]),
           "partial_r": r, "p": p, "partial_r_cov": rc, "p_cov": pc, "dev_partial_r": rd,
           "base_T_ccc": float(tb), "base_TZ": float(ccc(y, b)), "base_TZ_dev": float(ccc(yd, bd)), "train": tr, "dev": dv,
           "gate1": G1, "gate1_pass": bool(all(G1.values())), "gate2": G2, "gate2_pass": bool(all(G1.values()) and all(G2.values()))}
    desc = {"G_given_T_only": (pr(g, y, Zt), pr(gd, yd, Ztd))}
    for k in ["G_F", "G_C", "G_E", "G_flat7", *DIMS]:
        desc[k] = (pr(d[k].to_numpy(float), y, Z), pr(dd[k].to_numpy(float), yd, Zd))
    X, Xd = d[list(DIMS)].to_numpy(float), dd[list(DIMS)].to_numpy(float)
    e = np.zeros(len(y))
    for k in np.unique(f):
        a = f != k
        mu, sdv = X[a].mean(0), X[a].std(0)
        W = (X[a] - mu) / sdv
        e[~a] = (X[~a] - mu) / sdv @ np.linalg.solve(W.T @ W + 30 * np.eye(7), W.T @ (y[a] - y[a].mean()))
    desc["ridge7(lam=30, OOF)"] = (pr(e, y, Z), None)
    res["descriptive (train, dev partial r | T, Z)"] = desc
    json.dump(res, open(out / "result.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("cmd", choices=["score", "gate0", "plant", "test"])
    ap.add_argument("--out", default="outputs/indirect_severity")
    args = ap.parse_args()
    cfg = config_from_args(args)
    {"score": score, "gate0": gate0, "plant": plant, "test": test}[args.cmd](cfg, resolve(args.out))


if __name__ == "__main__":
    main()
