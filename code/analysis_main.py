
import numpy as np, pandas as pd, json, glob, os, sys
sys.path.insert(0, 'code')
from analyze_revision import load, get, ms, compare_to_ref, holm, boot_ci, ACTS, NAME
from scipy.stats import spearmanr, friedmanchisquare

def main_tables(exp, K_names, seeds):
    R = load(exp); out = {}
    det = []
    for a in ACTS:
        det.append(dict(act=NAME.get(a, a), acc=ms(get(R, a, lambda r: r['acc'])), macro_f1=ms(get(R, a, lambda r: r['macro_f1'])),
                        det_rate=ms(get(R, a, lambda r: r['det_rate'])), fpr=ms(get(R, a, lambda r: r['fpr'])),
                        train_s=f"{get(R,a,lambda r:r['train_s']).mean():.1f} ± {get(R,a,lambda r:r['train_s']).std(ddof=1):.1f}"))
    out['detection'] = pd.DataFrame(det)
    pc = []
    for a in ACTS:
        for k, c in enumerate(K_names):
            pc.append(dict(act=NAME.get(a, a), cls=c, precision=ms(get(R, a, lambda r: r['precision'][k])), recall=ms(get(R, a, lambda r: r['recall'][k])), f1=ms(get(R, a, lambda r: r['f1'][k]))))
    out['per_class'] = pd.DataFrame(pc)
    out['confusion'] = {NAME.get(a, a): np.mean([r['confusion'] for r in R if r['act'] == a], 0).round(1).tolist() for a in ACTS}
    cal = []
    for a in ACTS:
        row = dict(act=NAME.get(a, a), ece=ms(get(R, a, lambda r: r['calib']['ece'])), nll=ms(get(R, a, lambda r: r['calib']['nll']), 1, 3),
                   brier=ms(get(R, a, lambda r: r['calib']['brier']), 1, 3), conf_right=ms(get(R, a, lambda r: r['conf_right'])), conf_wrong=ms(get(R, a, lambda r: r['conf_wrong'])))
        if 'unseen' in R[0]:
            u = lambda k: get(R, a, lambda r: r['unseen'][k])
            row.update(conf_known=ms(u('conf_known')), conf_unseen=ms(u('conf_unseen')), fam_acc_unseen=ms(u('family_acc')), pred_normal_unseen=ms(u('pred_normal')),
                       detected_unseen=ms(u('detected')), pred_normal_known=ms(u('pred_normal_known')), fam_acc_known=ms(u('family_acc_known')),
                       auroc_msp=ms(u('auroc_msp'), 1, 3), auroc_entropy=ms(u('auroc_entropy'), 1, 3),
                       ece_known=ms(get(R, a, lambda r: r['unseen']['calib_known']['ece'])), ece_unseen=ms(get(R, a, lambda r: r['unseen']['calib_unseen']['ece'])))
        cal.append(row)
    out['calibration'] = pd.DataFrame(cal)
    keys = list(R[0]['adv'].keys()) if 'adv' in R[0] else []
    adv = []
    for a in ACTS:
        for k in keys:
            g = lambda f: get(R, a, lambda r: r['adv'][k][f])
            adv.append(dict(act=NAME.get(a, a), attack=k, all_robust=ms(g('all_robust_acc')), cond_robust=ms(g('cond_robust_acc')), all_evasion=ms(g('all_evasion')), cond_evasion=ms(g('cond_evasion')),
                            m_all_robust=g('all_robust_acc').mean() * 100, m_cond_robust=g('cond_robust_acc').mean() * 100, m_all_evasion=g('all_evasion').mean() * 100,
                            s_all_robust=g('all_robust_acc').std(ddof=1) * 100, s_all_evasion=g('all_evasion').std(ddof=1) * 100))
    out['adv'] = pd.DataFrame(adv)
    # subset sizes and shared subset
    sub = []; shared = []
    for s in seeds:
        recs = {a: np.load(f"runs/{exp}/rec/{a}_{s}.npz") for a in ACTS}
        n = None
        cc = {}
        for a in ACTS:
            z = recs[a]; n = n or None
            cc[a] = np.unpackbits(z['clean_correct']).astype(bool)
        L = min(len(v) for v in cc.values())
        r0 = [r for r in R if r['act'] == ACTS[0] and r['seed'] == s][0]; L = r0['n_attack']
        cc = {a: v[:L] for a, v in cc.items()}
        sh = np.all(np.stack(list(cc.values())), 0)
        sub.append(dict(seed=s, n_attack=L, shared=int(sh.sum()), **{NAME.get(a, a): int(cc[a].sum()) for a in ACTS}))
        for a in ACTS:
            z = recs[a]
            for k in keys:
                c = np.unpackbits(z[f'{k}__c']).astype(bool)[:L]; e = np.unpackbits(z[f'{k}__e']).astype(bool)[:L]
                shared.append(dict(seed=s, act=NAME.get(a, a), attack=k, shared_robust=float(c[sh].mean()), shared_evasion=float(e[sh].mean())))
    out['subsets'] = pd.DataFrame(sub); out['shared'] = pd.DataFrame(shared)
    # tests
    fam = {'macro_f1': lambda r: r['macro_f1'], 'acc': lambda r: r['acc'], 'ece': lambda r: r['calib']['ece']}
    if keys:
        fam['pgd10_0.05_all_robust'] = lambda r: r['adv']['pgd10_0.05']['all_robust_acc']
        fam['pgdN10_0.05_all_evasion'] = lambda r: r['adv']['pgdN10_0.05']['all_evasion']
    tests = {}
    for k, f in fam.items():
        c = compare_to_ref(R, f); tests[k] = dict(friedman_chi2=c['friedman_chi2'], friedman_p=c['friedman_p'], n=c['n'], table=c['table'].round(4).to_dict('records'))
    out['tests'] = tests
    if keys:
        gs = []
        for r in R:
            gs.append(dict(act=r['act'], seed=r['seed'], pgd=r['adv']['pgd10_0.05']['cond_robust_acc'], **r['grad']))
        G = pd.DataFrame(gs); out['grad'] = G
        out['grad_spearman'] = {k: [float(x) for x in spearmanr(G[k], G['pgd'])] for k in ['grad_l1_median', 'margin_median', 'ratio_median', 'linerr_median']}
    return R, out
