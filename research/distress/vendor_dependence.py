"""Joint sensitivity of staffing-report correctness and on-time delivery.

Offline re-evaluation of the original frozen policies; no model training.
See vendor_dependence.md for the interpretation and limitations.
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from sequential_reports import entries, menu, score, CAL, TEST, QUOTES, OLD, NEW, models, branches, values, D, N, LABELS
from cutoff_risk import lose_second
from matched_start import screen

OUT = D / 'vendor_dependence'
FEE = .00025
PRIMARY_Q = .8
ACCURACIES = (.60, .70, .75, .80, .85, .90, .95, 1.)
DELIVERIES = (.8, .9, .95, 1.)
METRICS = ('npv', 'fees', 'service', 'requests')


def endpoint(plan, world, deploy, correct):
    """Conditional outcome when the eventual staffing label is correct/wrong.

    Correctness is a latent evaluator variable; the policy never sees it.
    Every possible occupancy context still occurs; labels not purchased
    cannot influence the chosen action (validated in the original menu).
    """
    action, mask, _, _ = plan
    cash, work, load = world
    context = np.arange(N)
    branch = action[:, context % 3]
    buys = mask[:, context % 3]
    assert N == 12 and len(LABELS) == 4
    b, s = np.asarray(LABELS).T
    compatible = ((b[:, None] == (context // 3) % 2)
                  & ((s[:, None] == (deploy >= .1)) == correct))
    np.testing.assert_array_equal(compatible.sum(axis=0), np.ones(N))
    fees = FEE * buys.sum(axis=-1)
    gross = np.sum(cash[branch, context] * compatible) / N
    cost = np.sum(fees * compatible) / N
    service = np.sum(work[branch, context] * compatible) / load.sum()
    second = np.sum(buys.prod(axis=-1) * compatible) / N
    return np.array([gross - cost, cost, service, second])


def evaluate_endpoints():
    data = models()
    # Validate the independently constructed selective-parallel screen first.
    gates = pd.DataFrame(screen())
    rows = []
    # Each row corresponds to a seed, construction quote and 12 test economics.
    for build, seed in itertools.product(QUOTES, OLD+NEW+['DP']):
        flow = branches(seed, build)
        worlds = {k: values(env, flow) for k, env in data[build].items()}
        plans = menu(entries([worlds[k] for k in CAL]), FEE, FEE)
        timely = plans['adaptive']
        late = lose_second(plans)
        expected_first = np.mean(timely[3] != 'neither')
        # No second purchase is unconditional: in this price case all
        # requested staffing checks follow the occupancy report.
        assert set(timely[3]).issubset({'neither', 'start_B'})
        # Our comparison is a parallel order whenever a branch could change.
        start = (plans['both'][0] != plans['neither'][0]).any(0)
        gate = gates[(gates.seed == str(seed)) & (gates.build == build)].sort_values('rho_index')
        np.testing.assert_array_equal(start, gate.start.to_numpy(dtype=bool))
        np.testing.assert_array_equal(start, timely[3] != 'neither')
        np.testing.assert_array_equal(plans['both'][0], timely[0])
        parallel = (np.where(start[None, :], plans['both'][0], plans['neither'][0]),
                    np.broadcast_to(start[None, :, None], timely[1].shape), None, None)
        # Always-both, adaptive and selective-parallel act identically when
        # reports are timely, but charges differ.
        assert abs(start.mean()-expected_first)<1e-12
        for deploy, extra in TEST:
            case = worlds[deploy, extra]
            measures = {}
            for name, plan in [('timely', timely), ('late', late),
                               ('parallel', parallel), ('both', plans['both']),
                               ('neither', plans['neither'])]:
                ends = [endpoint(plan, case, deploy, b) for b in (False, True)]
                measures[name] = ends
                # Independently check against the original scorer which integrates
                # report-label probabilities rather than conditioning on correctness.
                for q in (.6, .8, 1.):
                    ref = score(plan, case, deploy, q, FEE, FEE, plans['neither'])
                    np.testing.assert_allclose((1-q)*ends[0] + q*ends[1],
                        [ref['npv'], ref['fees'], ref['service'], ref['both_buys']],
                        rtol=0, atol=1e-11)
            t0,t1 = measures['timely']
            l0,l1 = measures['late']
            k0,k1 = measures['parallel']
            n0,n1 = measures['neither']
            b0,b1 = measures['both']
            # Correctness cannot influence order probability before the second
            # label exists. It also cannot alter a fallback action using only B.
            np.testing.assert_allclose([t0[3],t1[3],l0[3],l1[3]],
                                       expected_first/2, rtol=0, atol=1e-12)
            np.testing.assert_allclose(l0,l1,rtol=0,atol=1e-12)
            np.testing.assert_allclose(n0,n1,rtol=0,atol=1e-12)
            for t,k,b in ((t0,k0,b0),(t1,k1,b1)):
                np.testing.assert_allclose([t[0]+t[1],t[2]],
                                           [k[0]+k[1],b[2]],rtol=0,atol=1e-12)
                np.testing.assert_allclose(t[[1,3]],
                    [1.5*FEE*expected_first, .5*expected_first], rtol=0,atol=1e-12)
                np.testing.assert_allclose(k[[1,3]],
                    [2*FEE*expected_first,expected_first],rtol=0,atol=1e-12)
            result = dict(seed=str(seed), build=build, deploy=deploy, extra=extra)
            for name, ends in measures.items():
                for b,e in zip(('wrong','correct'), ends):
                    for met, x in zip(METRICS, e):
                        result[f'{name}_{b}_{met}'] = x
            rows.append(result)
    result = pd.DataFrame(rows)
    # Reconcile against the archived fixed .8 timing calculation in all cells.
    archived = pd.read_csv(D/'case_balance/cutoff.csv', dtype={'seed':str})
    joint = result.merge(archived, on=['seed','build','deploy','extra'], validate='one_to_one')
    assert len(joint) == len(result) == len(archived) == 396
    for name, opt, met in [('adaptive','timely','npv'),('miss','late','npv'),
                           ('both','both','npv'),('neither','neither','npv'),
                           ('on_time_service','timely','service'),
                           ('late_service','late','service')]:
        exp = .8*joint[f'{opt}_correct_{met}'] + .2*joint[f'{opt}_wrong_{met}']
        np.testing.assert_allclose(joint[name], exp, rtol=0, atol=1e-11)
    return result


def mix(row, q, p, j, met):
    """j=P(timely AND correct) for a requested second report.

    As the decision to request is independent of eventual correctness in this
    model, applying the same conditional probabilities within every setting
    also preserves the marginals pooled across requested second reports.
    """
    probs = np.array([j, q-j, p-j, 1-q-p+j])
    assert (probs >= -1e-12).all() and abs(probs.sum()-1)<1e-12
    return (j*row[f'timely_correct_{met}'] + (q-j)*row[f'late_correct_{met}']
          + (p-j)*row[f'timely_wrong_{met}'] + (1-q-p+j)*row[f'late_wrong_{met}'])


def summarize(result):
    rows=[]
    thresholds=[]
    for alg in ('PPO','DP'):
        group=result[(result.seed=='DP')==(alg=='DP')]
        x=group.mean(numeric_only=True)
        for q,p in itertools.product(ACCURACIES, DELIVERIES):
            gains=[]
            for dependence,j in (('lower',max(0.,q+p-1)),
                                 ('independent',q*p),('upper',min(q,p))):
                values={met:mix(x,q,p,j,met) for met in METRICS}
                parallel = q*x['parallel_correct_npv']+(1-q)*x['parallel_wrong_npv']
                parallel_service = q*x['parallel_correct_service']+(1-q)*x['parallel_wrong_service']
                baseline = x['neither_correct_npv']
                gain=values['npv']-parallel
                gains.append(gain)
                assert abs(values['requests']-x['timely_correct_requests'])<1e-12
                rows.append(dict(algorithm=alg, accuracy=q, on_time=p, dependence=dependence,
                    timely_and_correct=j, accurate_given_on_time=j/p,
                    accurate_given_late=(q-j)/(1-p) if p<1 else np.nan,
                    staged_npv=values['npv'], parallel_npv=parallel, neither_npv=baseline,
                    staged_minus_parallel=gain, staged_minus_neither=values['npv']-baseline,
                    staged_service=values['service'], parallel_service=parallel_service))
            assert min(gains[0],gains[2])-1e-11 <= gains[1] <= max(gains[0],gains[2])+1e-11
        q=PRIMARY_Q
        good=q*x['timely_correct_npv']+(1-q)*x['timely_wrong_npv']
        bad=x['late_correct_npv']
        parallel=q*x['parallel_correct_npv']+(1-q)*x['parallel_wrong_npv']
        savings=good-parallel
        # A bound under any dependence of reporting correctness and punctuality.
        # First determine the adverse feasible endpoint, then use linearity
        # of the worst-case loss near the solution to solve its break-even.
        loss_correct=x['timely_correct_npv']-x['late_correct_npv']
        loss_wrong=x['timely_wrong_npv']-x['late_wrong_npv']
        assert loss_correct>0 and loss_correct>loss_wrong
        guarantee=1-savings/loss_correct
        assert guarantee>1-q and guarantee<=1
        j=max(q+guarantee-1,0)
        np.testing.assert_allclose(mix(x,q,guarantee,j,'npv'),parallel,rtol=0,atol=1e-11)
        independent=(parallel-bad)/(good-bad)
        thresholds.append(dict(algorithm=alg,accuracy=q,
            fee_saving=savings,correct_late_loss=loss_correct,wrong_late_loss=loss_wrong,
            independent_break_even=independent,adverse_dependence_break_even=guarantee))
    cases=pd.DataFrame(rows)
    limits=pd.DataFrame(thresholds)
    prior=pd.read_csv(D/'matched_start/comparisons.csv')
    prior=prior[prior.comparator=='selective_parallel']
    check=limits.merge(prior,on='algorithm',validate='one_to_one')
    np.testing.assert_allclose(check.independent_break_even,check.on_time_to_tie,
                               rtol=0,atol=1e-11)
    return cases,limits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    options=parser.parse_args()
    result=evaluate_endpoints()
    cases,limits=summarize(result)
    for name,f in [('endpoints',result),('dependence',cases),('thresholds',limits)]:
        path=OUT/(name+'.csv')
        if options.verify:
            pd.testing.assert_frame_equal(f,pd.read_csv(path,dtype={'seed':str}),
                check_dtype=False, rtol=1e-9,atol=1e-11)
        else:
            OUT.mkdir(parents=True,exist_ok=True)
            f.to_csv(path,index=False,float_format='%.13g')
    print(limits.to_string(index=False))
    print(cases[(cases.accuracy==PRIMARY_Q)&(cases.on_time==.9)][
        ['algorithm','dependence','accurate_given_on_time','staged_minus_parallel',
         'staged_minus_neither','staged_service']].to_string(index=False))
    print('Verified' if options.verify else 'Wrote',len(result),'paired endpoint evaluations and',
          len(cases),'joint scenarios.')


if __name__=='__main__':
    main()
