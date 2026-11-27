from dataclasses import replace
from types import SimpleNamespace

from cinemaready.pipeline import preview
from cinemaready.show_handoffs.service import load_samples, read_assay
from cinemaready.turnover_calendar.contracts import WindowRule
from cinemaready.turnover_calendar.service import assign_fold, build_windows
from cinemaready.cleanup_trend.trend_model import fit_kernel
from cinemaready.slot_backcheck.service import (
    check_point, door_state, lower_bound_disposition, performance, prepare_verification)
from cinemaready.usher_windows.service import plan_jobs


def kernel_row(key, day, outcome, observed=True, cohort='甲区', values=(1., 0., 0., 1., 0.)):
    return SimpleNamespace(key=key, day=day, outcome=outcome, observed=observed,
                           cohort=cohort, values=values)


def test_censored_lower_bound_never_pulls_level_down():
    # 未完工回执的已耗时只算下限：低于当前水平时不下拉
    rows = [kernel_row('a', 1, 10.), kernel_row('b', 2, 12.), kernel_row('c', 3, 11.)]
    base_level = fit_kernel(rows)[0][1]
    low_bound = kernel_row('z', 4, 2., observed=False)
    assert fit_kernel([*rows, low_bound])[0][1] == base_level
    # 同样的低读数若按完工处理会下拉水平，截尾不会
    observed_low = kernel_row('z', 4, 2.)
    assert fit_kernel([*rows, low_bound])[0][1] > fit_kernel([*rows, observed_low])[0][1]


def test_censored_lower_bound_raises_level_monotonically():
    rows = [kernel_row('a', 1, 10.), kernel_row('b', 2, 12.), kernel_row('c', 3, 11.)]
    base_level = fit_kernel(rows)[0][1]
    level_20 = fit_kernel([*rows, kernel_row('z', 4, 20., observed=False)])[0][1]
    level_30 = fit_kernel([*rows, kernel_row('z', 4, 30., observed=False)])[0][1]
    assert base_level < level_20 <= 20.
    assert level_30 >= level_20


def test_censored_receipt_joins_training_by_default(observation):
    row = read_assay({**observation, 'observed': False})
    assert assign_fold(row, WindowRule.standard()) == ('train', 'LOCKED_HISTORY')
    assert assign_fold(row, WindowRule.standard(allow_censor=False)) == (None, 'CENSORED_OUTCOME')


def test_late_censored_snapshot_keeps_as_of_evidence(observation):
    # 晚到的截尾快照跨过分窗截止时沿用当时的证据，不回填拟合窗
    late = read_assay({**observation, 'key': 'late', 'day': 37, 'received': 38,
                       'result_day': 40, 'outcome': 9., 'observed': False})
    assert assign_fold(late, WindowRule.standard()) == (None, 'RESULT_NOT_MATURE')
    base = read_assay(observation)
    assert build_windows((base, late)).train == build_windows((base,)).train


def test_censored_receipt_requires_elapsed_lower_bound(observation):
    accepted = read_assay({**observation, 'observed': False})
    assert accepted.observed is False and accepted.outcome is not None
    report = load_samples([{**observation, 'observed': False, 'outcome': None, 'result_day': None}], 96)
    assert not report.entries and report.issues[0].code == 'INVALID_CENSOR_MARKER'


def test_lower_bound_disposition_judges_against_door_line(prediction):
    line_values = (202.5, 54.0, 13.5, 20.0, 6.5, 26.5)  # 开门线 = 20 - 2 = 18
    over = replace(prediction, key='over', observed=False, outcome=19., input_values=line_values)
    pending = replace(prediction, key='pending', observed=False, outcome=9., input_values=line_values)
    done = replace(prediction, key='done', observed=True, outcome=25., input_values=line_values)
    unknown = replace(prediction, key='unknown', observed=False, outcome=99.,
                      input_values=line_values, missing=('minutes',))
    summary, rows = lower_bound_disposition([over, pending, done, unknown], '回放')
    assert (summary['单量'], summary['超窗'], summary['留待确认']) == (3, 1, 2)
    verdicts = {row['单号']: (row['判定'], row['开门线']) for row in rows}
    assert verdicts == {'over': ('超窗', 18.0), 'pending': ('留待确认', 18.0),
                        'unknown': ('留待确认', None)}  # 完工单不参与，开门线未知的留待确认


def test_censored_receipts_stay_out_of_completion_error(prediction):
    finished = replace(prediction, key='done', observed=True, outcome=prediction.score + 2)
    censored = replace(prediction, key='censored', observed=False, outcome=99.)
    bounds = prepare_verification([finished, censored])
    assert bounds.size == 1  # 校准误差带只用完工回执
    report = performance([check_point(finished, bounds), check_point(censored, bounds)])
    assert report.count == 1 and report.mae == 2.  # 回放完工误差不计截尾单


def test_censored_only_calibration_defers_without_deducting_workstations(prediction):
    # 同类（完工）回执不足以判断能否准时：转人工判读，先别扣工位
    safe_values = (202.5, 54.0, 13.5, 30.0, 6.5, 26.5)
    live = replace(prediction, key='live', input_values=safe_values)
    bounds = prepare_verification([replace(prediction, observed=False, outcome=30.)])
    assert bounds.size == 0
    plan = plan_jobs([check_point(live, bounds)], (), 6)
    assert plan.jobs[0].state == '人工判读' and plan.jobs[0].reason == 'INSUFFICIENT_CALIBRATION'
    assert plan.balance == plan.capacity == 6


def test_door_state_matches_estimate_lower_bound_and_line(prediction):
    values = (202.5, 54.0, 13.5, 20.0, 6.5, 26.5)  # 开门线 18
    on_time = replace(prediction, input_values=values)
    assert door_state(on_time, 17.) == '预计准时'
    assert door_state(on_time, 18.) == '预计超窗'
    cleaning = replace(prediction, observed=False, outcome=19., input_values=values)
    assert door_state(cleaning, 0.) == '已超窗'
    waiting = replace(prediction, observed=False, outcome=9., input_values=values)
    assert door_state(waiting, 0.) == '留待确认'
    unmeasured = replace(prediction, input_values=values, missing=('minutes',))
    assert door_state(unmeasured, 0.) == '开门线待复核'


def test_sample_censored_receipts_flow_through_windows_and_review():
    report = preview()
    windows = {row['时段']: row for row in report['sections'][1]['records'] if '截尾' in row}
    assert (windows['拟合']['截尾'], windows['校准']['截尾'],
            windows['回放']['截尾'], windows['当班']['截尾']) == (2, 1, 2, 1)
    assert {'量测': '截尾回执', '取值': 2} in report['sections'][3]['records']
    dispositions = {row['单号']: row['判定'] for row in report['sections'][4]['records']
                    if '已耗时下限' in row}
    assert dispositions == {'CH-1903': '超窗', 'CH-1941': '超窗', 'CH-1955': '留待确认'}
    # 完工误差只计完工单：回放实绩 + 回放截尾 = 回放窗单据
    mature = next(item['value'] for item in report['performance'] if item['label'] == '回放实绩样本')
    assert mature + windows['回放']['截尾'] == windows['回放']['单据']
    live = {row['key']: row for row in report['rows']}
    assert live['CH-1990']['door_state'] == '已超窗' and live['CH-1990']['door_line'] == 18.0


def test_workbench_door_judgment_is_consistent_with_estimate():
    for row in preview()['rows']:
        assert row['door_state'] in ('预计准时', '预计超窗', '已超窗', '留待确认', '开门线待复核')
        if row['door_state'] == '预计超窗':
            assert row['estimate'] >= row['door_line']
        elif row['door_state'] == '预计准时':
            assert row['estimate'] < row['door_line']


def test_export_voucher_reconciles_with_workbench_by_key():
    # 工作台和导出凭证按单号对账
    report = preview()
    rows = {row['key']: row for row in report['rows']}
    voucher = [item for item in report['sections'][7]['records'] if '单号' in item]
    expected = {key for key, row in rows.items() if row['state'] in ('已分派', '暂停', '人工判读')}
    assert {item['单号'] for item in voucher} == expected
    for item in voucher:
        assert item['区段'] == rows[item['单号']]['zone']
        assert item['处置'] == rows[item['单号']]['state']
