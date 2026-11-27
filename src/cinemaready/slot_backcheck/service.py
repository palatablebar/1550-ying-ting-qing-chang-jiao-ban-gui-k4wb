from math import ceil, isfinite, sqrt
from statistics import mean

from .contracts import Verification, Assessment, ModelReport
from .slices import replay_slices


def physical_residual_scale(point):
    return max(3., point.input_values[3]/5)


def door_line(point):
    """开门线：片尾至下一场分钟数预留 2 分钟开门验收。缺测 minutes 时无法定线。"""
    if 'minutes' in point.missing:
        return None
    return point.input_values[3] - 2


def door_state(point, estimate):
    """工作台开门判断：未完工回执按已耗时下限对开门线，其余按估时模型对开门线。"""
    line = door_line(point)
    if line is None:
        return '开门线待复核'
    if not point.observed and point.outcome is not None:
        return '已超窗' if point.outcome >= line else '留待确认'
    return '预计超窗' if estimate >= line else '预计准时'


def lower_bound_disposition(predictions, segment):
    """未完工回执：已耗时下限到开门线计超窗，未到的留待确认；两者都不计完工误差。"""
    rows = []
    over = pending = 0
    for raw in predictions:
        if raw.observed or raw.outcome is None:
            continue
        line = door_line(raw)
        if line is not None and raw.outcome >= line:
            verdict = '超窗'
            over += 1
        else:
            verdict = '留待确认'
            pending += 1
        rows.append({'时段': segment, '单号': raw.key, '分组': raw.cohort,
                     '已耗时下限': round(raw.outcome, 3),
                     '开门线': None if line is None else round(line, 3), '判定': verdict})
    summary = {'未完工回执': segment, '单量': len(rows), '超窗': over, '留待确认': pending}
    return summary, rows


def ranked_error(samples, coverage):
    if not 0 < coverage < 1:
        raise ValueError('区间比例应在零和一之间')
    ordered = sorted(samples)
    if not ordered:
        return None
    order = min(len(ordered)-1,ceil((len(ordered)+1)*coverage)-1)
    return ordered[order]


def cleaning_overrun_bound(entries, assurance):
    scaled = []
    for observation in entries:
        denom = physical_residual_scale(observation)
        scaled.append((observation.score - observation.outcome) / denom)
    inside = ranked_error([max(0,x) for x in scaled], max(assurance,.78))
    outside = ranked_error([max(0,-x) for x in scaled], max(assurance,.92))
    return (inside,outside)


def prepare_verification(pairs, *, coverage=.85):
    known = [item for item in pairs if item.outcome is not None and item.observed]
    if any(not isfinite(ticket.score) or not isfinite(ticket.outcome) for ticket in known):
        raise ValueError('区间估计要求有限的实绩和模型输出')
    if not known:
        return Verification('sparse-interval',(),0,None)
    return Verification('cleaning_overrun_bound',cleaning_overrun_bound(known,coverage),len(known),None)


def check_point(scored, bounds):
    if not isfinite(scored.score) or scored.score < 0:
        raise ValueError('连续预测必须为非负有限值')
    if not bounds.parameters:
        return Assessment(scored,scored.score,None,None,True)
    inner, outer = bounds.parameters
    scale = physical_residual_scale(scored)
    return Assessment(scored,scored.score,max(0.,scored.score-inner*scale),
                      scored.score+outer*scale,False)


def validate_predictions(scored, prepared):
    return tuple(check_point(record, prepared) for record in scored)


def performance(assessments):
    differences = []
    covered = []
    for view in assessments:
        outcome = view.raw.outcome
        if outcome is None or not view.raw.observed:
            continue
        differences.append(view.estimate - outcome)
        if view.lower is not None:
            covered.append(view.lower<=outcome<=view.upper)
    if not differences:
        return ModelReport('NO_MATURE_RESULT',0,None,None,(),None)
    return ModelReport('READY',len(differences),mean(map(abs,differences)),
                       sqrt(mean(delta**2 for delta in differences)),(),mean(covered) if covered else None)


def calibration_evidence(report):
    return [{'核验':report.status,'样本':report.count,'平均绝对误差':report.mae,
             '均方根误差':report.error,'区间覆盖':report.auxiliary}]


def sector_replay(checked, line):
    return replay_slices(checked,line,risk_model=False)


def boundary_diagnostics(checks, threshold):
    missed = high = above = seen = 0
    for review in checks:
        measured = review.raw.outcome
        if measured is not None and review.raw.observed:
            above += measured>=threshold
            seen += review.estimate>=threshold
            missed += review.estimate<threshold<=measured
            high += measured<threshold<=review.estimate
    return {'临界判断':'清场超窗', '实绩超线':above, '估计超线':seen, '额外复测':high, '漏查':missed}
