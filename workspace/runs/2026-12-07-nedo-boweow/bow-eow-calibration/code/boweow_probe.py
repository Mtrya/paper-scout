#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BOW/EOW 边界校准玩具探针（字级复刻，纯标准库）。

线程: runs/2026-12-07-nedo-boweow/bow-eow-calibration/
对象: 苏剑林《从子串到词：无监督分词的边界校准》 https://spaces.ac.cn/archives/12036

探针内容:
  Q1  合成语料(带真词表: 嵌套词对/高频搭配/单字词)上对比 经典BNLM vs 边界校准
      的边界 F1 / 词级 F1，并做 BOW-only / EOW-only / 全开 消融。
  Q2  q 温度插值 q_lam = sigmoid(lam * logit(q)), lam in {0,.25,.5,1,2} 的 F1-lam 曲线;
      退化关卡: (p_bow=p, q=0.5) 臂与经典臂切分逐位一致; lam=0 臂==bow_only; lam=1 臂==full。
  Q3  先粗后精迭代 1..R 轮的指标轨迹 + 真词表直接校准(上限臂) + 污染 V0(放大错误粘连块)。

复现: python3 boweow_probe.py --seed 20261207 --sentences 4000 --order 3
输出: boweow_results.json（与本脚本同目录）
"""
import argparse
import json
import math
import random
from collections import Counter, defaultdict

MISSING = -1000.0   # BytePiece v0.8.2+ 的查表缺失软惩罚
NEG_INF = float('-inf')

# ---------------- 合成语料定义 ----------------
# 真词表: 词 -> 采样权重。嵌套结构: 北京⊂北京大学, 大学⊂北京大学/大学生, 学生⊂大学生,
# 经济⊂经济学, 研究⊂研究生。'们' 只作后缀出现, 从不独立成词、从不作词首。
WORD_WEIGHTS = {
    # 单字词
    '我': 30, '你': 15, '他': 25, '的': 60, '了': 50, '很': 25, '在': 35, '有': 25,
    '不': 30, '去': 15, '吃': 12, '说': 15, '好': 30, '大': 15, '小': 10, '新': 10,
    '老': 8, '都': 18, '想': 15, '会': 15,
    # 双字词
    '我们': 40, '你们': 12, '他们': 30, '人们': 8,
    '今天': 35, '明天': 20, '天气': 20, '时候': 30, '什么': 35, '学习': 20, '学生': 15,
    '大学': 20, '北京': 25, '上海': 20, '朋友': 18, '时间': 22, '工作': 25, '生活': 18,
    '世界': 15, '妈妈': 12, '爸爸': 10, '早餐': 10, '大家': 15, '经济': 10, '研究': 12,
    '队员': 8, '中国': 20,
    # 三/四字词（含嵌套）
    '大学生': 12, '经济学': 8, '图书馆': 10, '研究生': 8, '计算机': 8, '北京大学': 15,
}
# 陷阱搭配: 前词后接特定词的概率（跨真词边界的高可预测转移, 无监督分词的粘连诱因）
BIGRAM_BOOST = {'什么': ('时候', 0.45), '很': ('好', 0.50), '去': ('北京', 0.30)}
TRAPS = [('什么', '时候'), ('很', '好'), ('去', '北京')]
NESTED = ['北京大学', '大学生', '经济学', '研究生']
NEVER_WORD_INITIAL = ['们']          # BOW 诊断: 从不作真词首的字
TRUE_VOCAB = set(WORD_WEIGHTS)


def gen_corpus(rng, n_sentences):
    words_list = list(WORD_WEIGHTS)
    weights = [WORD_WEIGHTS[w] for w in words_list]
    corpus = []
    for _ in range(n_sentences):
        length = rng.randint(6, 14)
        ws, prev = [], None
        for _ in range(length):
            if prev in BIGRAM_BOOST:
                tgt, p = BIGRAM_BOOST[prev]
                if rng.random() < p:
                    ws.append(tgt)
                    prev = tgt
                    continue
            w = rng.choices(words_list, weights=weights, k=1)[0]
            ws.append(w)
            prev = w
        corpus.append((''.join(ws), ws))
    return corpus


# ---------------- 字级 n-gram 语言模型 ----------------
class NGramLM:
    """统计 1..order 阶字 n-gram; 低于 min_count 的条件项剪除(查询走 MISSING 软惩罚)。"""

    def __init__(self, char_stream, order, min_count):
        self.n = order
        self.uni = Counter()
        self.ctx_count = Counter()          # 上下文串(1..order-1 长度)的出现次数
        self.cond = defaultdict(Counter)    # 上下文 tuple -> {下一字: 计数}
        total = 0
        for s in char_stream:
            total += len(s)
            for i, c in enumerate(s):
                self.uni[c] += 1
                for k in range(1, order):
                    if i - k < 0:
                        break
                    ctx = tuple(s[i - k:i])
                    self.ctx_count[ctx] += 1
                    self.cond[ctx][c] += 1
        self.total = total
        if min_count > 1:
            for ctx in list(self.cond.keys()):
                cc = self.cond[ctx]
                for c in list(cc.keys()):
                    if cc[c] < min_count:
                        del cc[c]
                if not cc:
                    del self.cond[ctx]
        self.alphabet = sorted(self.uni)
        self.log_p_global = {c: math.log(self.uni[c] / total) for c in self.alphabet}

    def logp(self, ctx, c):
        """ctx: 长度 0..n-1 的字符 tuple; 空表 -> 单字分布。"""
        if not ctx:
            return self.log_p_global[c]
        cc = self.cond.get(ctx)
        if cc is None or c not in cc:
            return MISSING
        return math.log(cc[c]) - math.log(self.ctx_count[ctx])


# ---------------- 边界校准估计（先粗后精的第二阶段） ----------------
def estimate_calibration(word_counts, lm, alphabet_size):
    """从初版词表 V0 的词频解析估计 p_bow 与 q(h)（层级后缀回退）。

    按 BytePiece algorithm.md 3.4 节:
      N_pre(h): V0 中词内经过状态窗口 h 的总频次; N_eow(h): 恰在窗口 h 末尾成词的频次;
      q(h) = (N_eow(h) + q(h[1:])) / (N_pre(h) + 1), q(()) = q0 = ΣN(w)/Σ|w|N(w);
      p_bow(b) = (N_pre((b,)) + A·p(b)) / (ΣN(w) + A)   (A=字母表大小, Dirichlet 先验)
    """
    n = lm.n
    n_pre = defaultdict(float)
    n_eow = defaultdict(float)
    tot_tokens = 0
    tot_chars = 0
    for w, cnt in word_counts.items():
        k = len(w)
        tot_tokens += cnt
        tot_chars += cnt * k
        for j in range(1, k + 1):
            h = tuple(w[max(0, j - n):j])
            n_pre[h] += cnt
            if j == k:
                n_eow[h] += cnt
    q0 = tot_tokens / tot_chars
    p_bow = {}
    denom = tot_tokens + alphabet_size
    for c in lm.alphabet:
        p_bow[c] = (n_pre.get((c,), 0.0) + alphabet_size * lm.uni[c] / lm.total) / denom
    q_table = {}

    def build(h):
        if not h:
            return q0
        if h in q_table:
            return q_table[h]
        val = (n_eow.get(h, 0.0) + build(h[1:])) / (n_pre.get(h, 0.0) + 1.0)
        q_table[h] = val
        return val

    for h in list(n_pre.keys()):
        build(h)
    diags = {
        'q0': q0,
        'total_tokens': tot_tokens,
        'total_chars': tot_chars,
        'n_pre_sum_1order': sum(v for k, v in n_pre.items() if len(k) == 1),
        'q_min': min(q_table.values()) if q_table else None,
        'q_max': max(q_table.values()) if q_table else None,
        'q_table_size': len(q_table),
    }
    return p_bow, q_table, q0, diags


class Calib:
    """校准打分: 词首发射 log p_bow(c); 切刀 log q_lam(h); 延续 log(1-q_lam(h))。

    p_bow=None  -> 词首退回全局单字分布(关闭 BOW 校准);
    q_table={} + q0=0.5 -> q 恒 0.5(关闭 EOW 校准/退化臂);
    lam: 温度插值 q_lam = sigmoid(lam * logit(q)), lam=1 为原值, lam=0 恒 0.5。
    """

    def __init__(self, n, p_bow, log_p_global, q_table, q0, lam=1.0):
        self.n = n
        self.p_bow = p_bow
        self.log_p_global = log_p_global
        self.q_table = q_table
        self.q0 = q0
        self.lam = lam
        self._cut_cache = {}
        self._cont_cache = {}

    def q_raw(self, h):
        qt = self.q_table
        while h:
            v = qt.get(h)
            if v is not None:
                return v
            h = h[1:]
        return self.q0

    def _q_lam(self, h):
        q = self.q_raw(h)
        if self.lam != 1.0:
            q = min(max(q, 1e-9), 1.0 - 1e-9)
            z = math.log(q / (1.0 - q)) * self.lam
            q = 1.0 / (1.0 + math.exp(-z))
        return q

    def log_bow(self, c):
        if self.p_bow is not None:
            return math.log(self.p_bow[c])
        return self.log_p_global[c]

    def log_cut(self, h):
        v = self._cut_cache.get(h)
        if v is None:
            v = math.log(self._q_lam(h))
            self._cut_cache[h] = v
        return v

    def log_cont(self, h):
        v = self._cont_cache.get(h)
        if v is None:
            v = math.log(1.0 - self._q_lam(h))
            self._cont_cache[h] = v
        return v


# ---------------- Viterbi（n 标签, 转移矩阵可折叠进动态概率） ----------------
def viterbi(sent, lm, calib=None):
    """返回切分词列表。经典臂 calib=None; 校准臂传 Calib。

    状态 v ∈ {0..n-1} 表示当前字是词内第 v+1 字(截断于 n); 
    转移: 任意 u->0 为"结束上词开新词"(携带 q(h_u)), u->min(u+1,n-1) 为"延续"(携带 1-q(h_u))。
    """
    n = lm.n
    l = len(sent)
    H = [[NEG_INF] * n for _ in range(l)]
    BP = [[-1] * n for _ in range(l)]
    H[0][0] = calib.log_bow(sent[0]) if calib else lm.logp((), sent[0])
    for i in range(1, l):
        c = sent[i]
        Hi, HB, Hprev = H[i], BP[i], H[i - 1]
        for v in range(n):
            if v == 0:
                e = calib.log_bow(c) if calib else lm.logp((), c)
            else:
                if v > i:
                    continue
                e = lm.logp(tuple(sent[i - v:i]), c)
            best, bu = NEG_INF, -1
            for u in range(n):
                hs = Hprev[u]
                if hs == NEG_INF:
                    continue
                wlen = u + 1 if u + 1 < n else n
                if i - wlen < 0:
                    continue
                h = tuple(sent[i - wlen:i])
                if v == 0:
                    t = calib.log_cut(h) if calib else 0.0
                elif v == (u + 1 if u + 1 < n else n - 1):
                    t = calib.log_cont(h) if calib else 0.0
                else:
                    continue
                s = hs + t
                if s > best:
                    best, bu = s, u
            if bu < 0:
                continue
            Hi[v] = best + e
            HB[v] = bu
    best, bv = NEG_INF, -1
    for v in range(n):
        if H[l - 1][v] == NEG_INF:
            continue
        wlen = v + 1 if v + 1 < n else n
        if l - wlen < 0:
            continue
        f = H[l - 1][v] + (calib.log_cut(tuple(sent[l - wlen:l])) if calib else 0.0)
        if f > best:
            best, bv = f, v
    states = [0] * l
    v = bv
    for i in range(l - 1, -1, -1):
        states[i] = v
        v = BP[i][v]
    starts = [i for i in range(l) if states[i] == 0]
    words = []
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else l
        words.append(sent[s:e])
    return words


# ---------------- 评测 ----------------
def word_spans(words):
    spans, pos = [], 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w)
    return spans


def boundary_set(words):
    return {e for (s, e) in word_spans(words)[:-1]} if len(words) else set()


def evaluate(corpus, segs):
    tp = fp = fn = 0
    w_match = w_pred = w_true = 0
    pred_types = set()
    true_tokens = 0
    len_sum = 0
    trap_hit = {t: [0, 0] for t in TRAPS}          # pair -> [cut, total]
    nested_cut = {w: [0, 0] for w in NESTED}       # word -> [internal-cut, total]
    bad_start = Counter()
    sc_total = sc_match = 0                        # 预测单字 token 数 / 命中真单字词数
    for (chars, true_ws), pred_ws in zip(corpus, segs):
        l = len(chars)
        tb = boundary_set(true_ws)
        pb = boundary_set(pred_ws)
        tp += len(tb & pb)
        fp += len(pb - tb)
        fn += len(tb - pb)
        ts = set(word_spans(true_ws))
        ps = word_spans(pred_ws)
        w_match += len(ts & set(ps))
        w_pred += len(ps)
        w_true += len(ts)
        pred_types.update(pred_ws)
        true_tokens += len(true_ws)
        len_sum += sum(len(w) for w in pred_ws)
        # 陷阱搭配: 真值中相邻的 (a,b), 预测是否在 a|b 处切刀
        pos = 0
        for i, w in enumerate(true_ws[:-1]):
            pos += len(w)
            nxt = true_ws[i + 1]
            if (w, nxt) in trap_hit:
                trap_hit[(w, nxt)][1] += 1
                if pos in pb:
                    trap_hit[(w, nxt)][0] += 1
        # 嵌套词内部是否被误切
        for s, e in ts:
            tok = chars[s:e]
            if tok in nested_cut:
                nested_cut[tok][1] += 1
                if any(s < p < e for p in pb):
                    nested_cut[tok][0] += 1
        # 从不作真词首的字被当词首
        for s, _ in ps:
            if chars[s] in NEVER_WORD_INITIAL:
                bad_start[chars[s]] += 1
        # 单字 token 统计（BOW/EOW 对单字功能词隔离能力的影响）
        for s, e in ps:
            if e - s == 1:
                sc_total += 1
                if (s, e) in ts:
                    sc_match += 1
    bP = tp / (tp + fp) if tp + fp else 0.0
    bR = tp / (tp + fn) if tp + fn else 0.0
    wP = w_match / w_pred if w_pred else 0.0
    wR = w_match / w_true if w_true else 0.0
    lex_recall = len(pred_types & TRUE_VOCAB) / len(TRUE_VOCAB)
    lex_prec = len(pred_types & TRUE_VOCAB) / len(pred_types) if pred_types else 0.0
    return {
        'boundary': {'precision': round(bP, 4), 'recall': round(bR, 4),
                     'f1': round(2 * bP * bR / (bP + bR) if bP + bR else 0.0, 4)},
        'word': {'precision': round(wP, 4), 'recall': round(wR, 4),
                 'f1': round(2 * wP * wR / (wP + wR) if wP + wR else 0.0, 4)},
        'lexicon_recall': round(lex_recall, 4),
        'lexicon_precision': round(lex_prec, 4),
        'pred_vocab_size': len(pred_types),
        'mean_word_len': round(len_sum / w_pred, 4) if w_pred else 0.0,
        'trap_cut_rate': {f'{a}|{b}': round(c / t, 4) if t else None
                          for (a, b), (c, t) in trap_hit.items()},
        'nested_internal_cut_rate': {w: round(c / t, 4) if t else None
                                     for w, (c, t) in nested_cut.items()},
        'bad_wordstart': dict(bad_start),
        'single_char_tokens': sc_total,
        'single_char_matched': sc_match,
    }


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--sentences', type=int, default=4000)
    ap.add_argument('--order', type=int, default=3)
    ap.add_argument('--lm-min-count', type=int, default=5)
    ap.add_argument('--vocab-min-count', type=int, default=3)
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--out', default='boweow_results.json')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    corpus = gen_corpus(rng, args.sentences)
    lm = NGramLM((''.join(ws) for _, ws in corpus), args.order, args.lm_min_count)
    alphabet_size = len(lm.alphabet)
    log_p_global = lm.log_p_global
    global_p = {c: lm.uni[c] / lm.total for c in lm.alphabet}

    def segment_all(calib):
        return [viterbi(chars, lm, calib) for chars, _ in corpus]

    def counts_of(segs):
        cnt = Counter()
        for ws in segs:
            cnt.update(ws)
        return cnt

    def vocab_of(cnt):
        return {w: c for w, c in cnt.items() if c >= args.vocab_min_count}

    def make_calib(vocab_counts, lam=1.0, bow=True, eow=True):
        p_bow, q_tab, q0, _ = estimate_calibration(vocab_counts, lm, alphabet_size)
        return Calib(lm.n, p_bow if bow else None, log_p_global,
                     q_tab if eow else {}, q0 if eow else 0.5, lam=lam)

    results = {'config': vars(args) | {
        'alphabet_size': alphabet_size,
        'true_vocab_size': len(TRUE_VOCAB),
        'traps': [f'{a}|{b}' for a, b in TRAPS],
        'nested': NESTED,
    }}

    # 语料与真值统计
    true_cnt = counts_of([ws for _, ws in corpus])
    results['corpus'] = {
        'sentences': len(corpus),
        'chars': lm.total,
        'true_tokens': sum(true_cnt.values()),
        'true_vocab_size': len(true_cnt),
        'true_mean_word_len': round(sum(len(w) * c for w, c in true_cnt.items())
                                    / sum(true_cnt.values()), 4),
        'nested_counts': {w: true_cnt[w] for w in NESTED},
        'trap_counts': {f'{a}|{b}': sum(1 for _, ws in corpus
                                        for i in range(len(ws) - 1) if ws[i] == a and ws[i+1] == b)
                        for a, b in TRAPS},
    }

    # ---- 经典臂（无校准） ----
    segs_classic = segment_all(None)
    results['arms'] = {'classic': evaluate(corpus, segs_classic)}

    # ---- 两阶段: V0 来自经典臂 ----
    V0 = vocab_of(counts_of(segs_classic))
    p_bow0, q_tab0, q00, est_diag = estimate_calibration(V0, lm, alphabet_size)
    results['estimation'] = est_diag | {
        'V0_size': len(V0),
        'V0_false_chunks': sorted(((w, c) for w, c in V0.items() if w not in TRUE_VOCAB),
                                  key=lambda x: -x[1])[:20],
        'p_bow_key': {c: round(p_bow0[c], 5) for c in ['们', '好', '大', '学', '京', '时']},
        'p_global_key': {c: round(global_p[c], 5) for c in ['们', '好', '大', '学', '京', '时']},
        'q_key': {f'q({k})': round(q_tab0.get(tuple(k), q00 if not tuple(k) else
                                                    q_tab0.get(tuple(k[1:]), q00)), 4)
                  for k in ['北京', '北京大学', '很', '什么', '时候', '大学', '的', '了', '我']},
    }

    # ---- 消融臂 ----
    calib_degen = Calib(lm.n, None, log_p_global, {}, 0.5)                 # p_bow=p, q=0.5
    calib_bow_only = Calib(lm.n, p_bow0, log_p_global, {}, 0.5)            # 仅 BOW
    calib_eow_only = Calib(lm.n, None, log_p_global, q_tab0, q00)          # 仅 EOW
    calib_full = Calib(lm.n, p_bow0, log_p_global, q_tab0, q00, lam=1.0)   # 全开
    segs_degen = segment_all(calib_degen)
    segs_bow = segment_all(calib_bow_only)
    segs_eow = segment_all(calib_eow_only)
    segs_full = segment_all(calib_full)
    results['arms']['degen_q05'] = evaluate(corpus, segs_degen)
    results['arms']['bow_only'] = evaluate(corpus, segs_bow)
    results['arms']['eow_only'] = evaluate(corpus, segs_eow)
    results['arms']['full'] = evaluate(corpus, segs_full)

    # 退化关卡: 逐句逐位比对
    mismatch = sum(1 for a, b in zip(segs_classic, segs_degen) if a != b)
    results['degeneracy_check'] = {
        'identical_to_classic': mismatch == 0,
        'sentences_differing': mismatch,
    }

    # ---- λ 温度插值 ----
    lam_segs = {}
    results['lambda_sweep'] = {}
    for lam in [0.0, 0.25, 0.5, 1.0, 2.0]:
        segs_l = segment_all(Calib(lm.n, p_bow0, log_p_global, q_tab0, q00, lam=lam))
        lam_segs[lam] = segs_l
        key = ('0' if lam == 0 else '1' if lam == 1 else str(lam).rstrip('0').rstrip('.'))
        results['lambda_sweep'][key] = evaluate(corpus, segs_l)
    results['lambda_check'] = {
        'lam0_equals_bow_only': lam_segs[0.0] == segs_bow,
        'lam1_equals_full': lam_segs[1.0] == segs_full,
    }

    # ---- Q3: 先粗后精迭代 ----
    V = dict(V0)
    iter_rows = []
    for t in range(1, args.rounds + 1):
        calib_t = make_calib(V)
        segs_t = segment_all(calib_t)
        m = evaluate(corpus, segs_t)
        m['round'] = t
        m['q_beijing'] = round(calib_t.q_raw(('北京',)), 4)
        m['q_hen'] = round(calib_t.q_raw(('很',)), 4)
        m['q_de'] = round(calib_t.q_raw(('的',)), 4)
        m['V_size'] = len(V)
        iter_rows.append(m)
        V = vocab_of(counts_of(segs_t))
    results['iteration'] = iter_rows

    # 上限臂: 真词表直接校准（不经经典第一遍的误差）
    segs_upper = segment_all(make_calib(dict(true_cnt)))
    results['arms']['upper_true_vocab'] = evaluate(corpus, segs_upper)

    # 污染臂: 放大经典臂的错误粘连块 ×3
    classic_cnt = counts_of(segs_classic)
    false_chunks = [(w, c) for w, c in classic_cnt.items() if w not in TRUE_VOCAB]
    top_false = sorted(false_chunks, key=lambda x: (-x[1], -len(x[0])))[:5]
    V_pol = dict(V0)
    for w, c in top_false:
        V_pol[w] = V_pol.get(w, c) * 3
    segs_pol = segment_all(make_calib(V_pol))
    results['arms']['polluted_V0'] = evaluate(corpus, segs_pol)
    results['pollution'] = {
        'inflated_chunks': [(w, c, V_pol[w]) for w, c in top_false],
        'f1_drop_vs_full': round(results['arms']['full']['boundary']['f1']
                                 - results['arms']['polluted_V0']['boundary']['f1'], 4),
    }

    # 汇总自检
    results['self_check'] = {
        'degen_identical': results['degeneracy_check']['identical_to_classic'],
        'lam0_equals_bow_only': results['lambda_check']['lam0_equals_bow_only'],
        'lam1_equals_full': results['lambda_check']['lam1_equals_full'],
        'p_bow_sums_to_1': abs(sum(p_bow0.values()) - 1.0) < 1e-6,
        'q_in_range': all(0.0 < v < 1.0 for v in q_tab0.values()),
    }

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    # 控制台摘要
    def row(name, m):
        b, w = m['boundary'], m['word']
        print(f"{name:>16}  bF1={b['f1']:.4f} (P{b['precision']:.3f}/R{b['recall']:.3f})  "
              f"wF1={w['f1']:.4f}  词长={m['mean_word_len']:.2f}  词表={m['pred_vocab_size']}")
    print(f"== 语料: {results['corpus']['sentences']} 句 / {results['corpus']['chars']} 字 / "
          f"真词表 {results['corpus']['true_vocab_size']} / 真均词长 {results['corpus']['true_mean_word_len']}")
    for name in ['classic', 'degen_q05', 'bow_only', 'eow_only', 'full', 'upper_true_vocab', 'polluted_V0']:
        row(name, results['arms'][name])
    print('退化关卡:', results['degeneracy_check'], results['lambda_check'])
    print('自检:', results['self_check'])
    for lam_key, m in results['lambda_sweep'].items():
        print(f"lam={lam_key:>4}  bF1={m['boundary']['f1']:.4f}  wF1={m['word']['f1']:.4f}")
    for m in iter_rows:
        print(f"iter round {m['round']}  bF1={m['boundary']['f1']:.4f}  词长={m['mean_word_len']:.2f}  "
              f"q(北京)={m['q_beijing']}  词表={m['V_size']}")


if __name__ == '__main__':
    main()
