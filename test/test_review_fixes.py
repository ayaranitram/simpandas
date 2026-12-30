# -*- coding: utf-8 -*-
"""
Regression tests for the problems found reviewing the units handling,
the table operations and the file round trips.
"""
import operator

import numpy as np
import pandas as pd
import pytest
from unyts import units

from simpandas import SimDataFrame, SimSeries, concat, read_json, write_json
from simpandas.common.unit_operations import compatible
from simpandas.writers.schedule import write_schedule

# unyts 1.0.1 relates volume with mass, and a volume with a rate
needs_new_unyts = pytest.mark.skipif(compatible('kg', 'm3') or compatible('stb', 'stb/day'),
                                     reason="this version of unyts relates units of different dimensions")


def frame(data, units_=None, **kwargs):
    return SimDataFrame(data, units=units_, **kwargs)


def values_of(obj):
    return obj.as_pandas().to_numpy().tolist()


def units_of(obj):
    return dict(zip(obj.columns, obj._units_list()))


@pytest.fixture
def lengths():
    return frame({'A': [1., 2.], 'B': [3., 4.]}, {'A': 'm', 'B': 'm'})


@pytest.fixture
def mixed():
    return frame({'A': [1., 3.], 'B': [2., 6.]}, {'A': 'm', 'B': 'psi'})


class TestUnnamedIndexWithUnits:
    def test_comparison_and_mask(self):
        df = frame({'A': [1., 2.], 'B': [3., 4.]}, {'A': 'm', 'B': 'm'}, index_units='days')
        assert values_of(df > 1.5) == [[False, True], [True, True]]
        assert (df > 1.5).index_units == 'days'
        assert np.isnan(values_of(df[df > 1.5])[0][0])

    def test_row_aggregate(self):
        df = frame({'A': [1.], 'B': [3.]}, {'A': 'm', 'B': 's'}, index_units='days')
        with pytest.warns(UserWarning):
            assert values_of(df.max(axis=1)) == [[3.]]


class TestFilter:
    @pytest.fixture
    def wells(self):
        return frame({'WOPR:P1': [1., 5.], 'WOPR:P2': [3., 1.], 'WOPR:2': [7., 8.], 'W': ['P1', 'P2']})

    @pytest.mark.parametrize('conditions, rows', [
        ('WOPR:P1>2', [1]),
        ('2<WOPR:P1', [1]),
        ('WOPR:P1>2.5', [1]),
        ("W=='P1'", [0]),
        ("'WOPR:P1'>'WOPR:P2'", [1]),
        ('P1>2', [1]),
        ('WOPR:P1 *2>5', [1]),
        ("'WOPR:P1'*2>5", [1]),
        ('[WOPR:P1]*2>5', [1]),
        ('(WOPR:P1+WOPR:P2)*2>11', [1]),
        ('2*WOPR:P1>5', [1]),
        ('*:P1>2', [1]),
    ])
    def test_filter(self, wells, conditions, rows):
        assert list(wells.filter(conditions).index) == rows

    def test_getitem(self, wells):
        assert list(wells['WOPR:P1>2'].index) == [1]


class TestMissingValues:
    def test_one_value_per_column(self):
        df = frame({'A': [np.nan, 2.]}, {'A': 'm'})
        assert values_of(df - df.mean()) == pytest.approx(np.array([[np.nan], [0.]]), nan_ok=True)

    def test_single_value(self):
        df = frame({'A': [np.nan, 2.]}, {'A': 'm'})
        assert values_of(df * SimSeries([3])) == pytest.approx(np.array([[np.nan], [6.]]), nan_ok=True)

    def test_column_without_value(self, lengths):
        result = lengths + SimSeries([1.], index=['A'], units='m')
        assert result.as_pandas()['A'].tolist() == [2., 3.]
        assert result.as_pandas()['B'].isna().all()


class TestReflectedOperators:
    def test_different_powers(self):
        length = SimSeries([2.], units='m', name='a')
        product, ratio = units(3, 'ft2') * length, units(3, 'ft2') / length
        assert (values_of(product), product.units) == (pytest.approx([19.685039]), 'ft3')
        assert (values_of(ratio), ratio.units) == (pytest.approx([0.4572]), 'ft')

    def test_frame(self, lengths):
        result = units(3, 'ft2') * lengths[['A']]
        assert values_of(result)[1] == pytest.approx([19.685039])
        assert units_of(result) == {'A': 'ft3'}

    def test_same_power_and_without_units(self):
        result = units(3, 'ft') * SimSeries([2.], units='m', name='a')
        assert (values_of(result), result.units) == (pytest.approx([19.685039]), 'ft2')
        result = units(3, 'ft') / SimSeries([2.], units='dimensionless', name='a')
        assert (values_of(result), result.units) == ([1.5], 'ft')


class TestDifferentUnitForEachItem:
    def test_products(self, mixed):
        ratio = mixed.std() / mixed.mean()
        assert ratio.units == 'dimensionless'
        assert values_of(ratio) == pytest.approx([2 ** 0.5 / 2, 8 ** 0.5 / 4])
        assert (mixed.mean() * mixed.std()).units == {'A': 'm2', 'B': 'psi2'}
        assert (mixed.mean() * mixed.count()).units == {'A': 'm', 'B': 'psi'}

    def test_addition_converts(self, mixed):
        other = SimSeries([1., 1.], index=['A', 'B'], units={'A': 'ft', 'B': 'psi'})
        result = mixed.mean() + other
        assert values_of(result) == pytest.approx([2.3048, 5.])
        assert result.units == {'A': 'm', 'B': 'psi'}

    def test_power_by_a_number_for_each_item(self, mixed):
        result = mixed.mean() ** mixed.count()
        assert (values_of(result), result.units) == ([4., 16.], {'A': 'm2', 'B': 'psi2'})

    def test_missing_items_and_comparison(self, mixed):
        result = mixed.mean() + mixed[['A']].mean()
        assert (values_of(result), result.units) == ([4., 4.], {'A': 'm', 'B': 'psi'})
        flags = mixed.mean() > mixed.std()
        assert (values_of(flags), flags.units) == ([True, True], 'unitless')

    def test_reflected(self, mixed):
        inverse = 1 / mixed.mean()
        assert values_of(inverse) == [0.5, 0.25]
        assert inverse.units == {'A': 'm-1', 'B': 'psi-1'}
        product = units(1, 'ft') * mixed.mean()
        assert values_of(product) == pytest.approx([2 / 0.3048, 4.])
        assert product.units == {'A': 'ft2', 'B': 'ft*psi'}


class TestMaskAssignment:
    def test_mask_in_another_order(self, lengths):
        lengths[(lengths > 1.5)[['B', 'A']]] = units(1, 'ft')
        assert np.array(values_of(lengths)) == pytest.approx(np.array([[1, 0.3048], [0.3048, 0.3048]]))

    def test_mask_with_less_columns(self, lengths):
        lengths[(lengths > 3.5)[['B']]] = units(1, 'ft')
        assert np.array(values_of(lengths)) == pytest.approx(np.array([[1, 3], [2, 0.3048]]))

    def test_numpy_mask(self, lengths):
        lengths[(lengths.as_pandas() > 1.5).to_numpy()] = units(1, 'ft')
        assert np.array(values_of(lengths)) == pytest.approx(np.array([[1, 0.3048], [0.3048, 0.3048]]))
        lengths[(lengths.as_pandas() == 1).to_numpy()] = 5
        assert values_of(lengths)[0][0] == 5
        assert units_of(lengths) == {'A': 'm', 'B': 'm'}


class TestPercentageAndFraction:
    def test_concat(self):
        result = concat([frame({'A': [50.]}, {'A': 'percentage'}), frame({'A': [0.1]}, {'A': 'fraction'})])
        assert values_of(result) == [[50.], [pytest.approx(10.)]]
        assert units_of(result) == {'A': 'percentage'}

    def test_rows_and_addition(self):
        df = frame({'A': [50.], 'B': [0.6]}, {'A': 'percentage', 'B': 'fraction'})
        assert values_of(df.max(axis=1)) == [[pytest.approx(60.)]]
        assert values_of(df[['A']] + units(0.1, 'fraction')) == [[pytest.approx(60.)]]

    def test_products_keep_the_other_unit(self):
        thickness = SimSeries([10.], units='m', name='h')
        net_to_gross = SimSeries([0.5], units='fraction', name='h')
        for result in (thickness * net_to_gross, net_to_gross * thickness):
            assert (values_of(result), result.units) == ([5.], 'm')

    def test_mean_of_a_percentage(self):
        df = frame({'A': [40., 60.], 'B': [1., 3.]}, {'A': 'percentage', 'B': 'm'})
        assert values_of(df - df.mean()) == [[-10., -1.], [10., 1.]]
        assert values_of(df > df.mean()) == [[False, False], [True, True]]
        df[df.as_pandas() > 50] = units(0.7, 'fraction')
        assert df.as_pandas()['A'].tolist() == pytest.approx([40., 70.])


class TestConcatSeries:
    def test_different_names(self):
        result = concat([SimSeries([1.], units='m', name='a'), SimSeries([1.], units='ft', name='b')])
        assert np.ravel(values_of(result)) == pytest.approx([1., 0.3048])
        assert list(units_of(result).values()) == ['m']


class TestSlope:
    def test_compatible_units(self):
        df = frame({'MD': [1., 2., 3.], 'TVD': [3., 6., 9.]}, {'MD': 'm', 'TVD': 'ft'})
        result = df.slope(x='MD', y='TVD')
        assert values_of(result)[0] == pytest.approx([0.9144])
        assert units_of(result) == {'slope_of_TVD': None}
        assert units_of(df) == {'MD': 'm', 'TVD': 'ft'}


class TestTranspose:
    def test_units_changed_while_transposed(self, lengths):
        transposed = lengths.T
        transposed[0] = SimSeries([10., 20.], index=['A', 'B'], units='ft')
        transposed[1] = SimSeries([10., 20.], index=['A', 'B'], units='ft')
        assert units_of(transposed.T) == {'A': 'ft', 'B': 'ft'}
        transposed = lengths.T
        transposed.set_units(['s', 's'])
        assert units_of(transposed.T) == {'A': 's', 'B': 's'}

    def test_units_not_changed(self, mixed):
        transposed = mixed.T
        transposed[0] = [5., 6.]
        assert units_of(transposed.T) == {'A': 'm', 'B': 'psi'}


class TestJsonOrient:
    @pytest.mark.parametrize('orient', ['columns', 'index', 'split', 'records', 'table', None])
    def test_round_trip(self, tmp_path, orient):
        df = frame({'A': [1., 2.], 'B': [3., 4.]}, {'A': 'm', 'B': 'psi'},
                   index=pd.DatetimeIndex(['2020-01-01', '2020-01-02'], name='DATE'))
        path = str(tmp_path / 'data.json')
        write_json(df, path, **({'orient': orient} if orient else {}))
        result = read_json(path)
        assert list(result.columns) == ['A', 'B']
        assert list(result.index) == list(df.index)
        assert values_of(result) == values_of(df)
        assert units_of(result) == {'A': 'm', 'B': 'psi'}


class TestRowResults:
    def test_labels_equal_to_the_columns(self):
        df = frame({0: [1., 2.], 1: [3., 4.], 2: [5., 9.]}, {0: 'm', 1: 'psi', 2: 's'},
                   index=pd.Index([0, 1], name='TIME'), index_units='days')
        for method in ('sem', 'skew', 'nunique'):
            result = getattr(df, method)(axis=1)
            assert not isinstance(result.units, dict)
            assert (result.index.name, result.index_units) == ('TIME', 'days')
        assert df.sem().units == {0: 'm', 1: 'psi', 2: 's'}


class TestCompleteIndex:
    @pytest.fixture
    def rates(self):
        return frame({'Q': [2.] * 61}, {'Q': 'stb/day'}, index=pd.date_range('2020-01-01', periods=61, name='DATE'))

    @pytest.mark.parametrize('agg', ['integrate', 'cumsum'])
    def test_calculated_once(self, rates, agg):
        for period in ('monthly', 'yearly'):
            expected = getattr(rates, period)(agg)
            result = getattr(rates, period)(agg, complete_index=True)
            assert np.array(values_of(result)) == pytest.approx(np.array(values_of(expected)))
            assert units_of(result) == units_of(expected)

    def test_missing_days(self, rates):
        result = rates.iloc[[0, 30, 60]].monthly('integrate', complete_index=True)
        assert np.ravel(values_of(result)) == pytest.approx([62., 58., 0.])


class TestScheduleHistory:
    def write(self, tmp_path, data):
        index = pd.date_range('2020-01-01', periods=2, name='DATE')
        path = tmp_path / 'wells.sch'
        write_schedule(frame(data, index=index), str(path))
        return path.read_text()

    def test_history_rates_with_simulated_pressures(self, tmp_path):
        text = self.write(tmp_path, {'WOPRH:P1': [12., 13.], 'WBHP:P1': [100., 101.], 'WTHP:P1': [10., 11.]})
        assert 'WCONPROD' not in text
        assert text.count('WCONHIST') == 2
        assert 'P1 OPEN ORAT 12 4* 10 100 /' in text

    def test_same_keyword_for_all_the_dates(self, tmp_path):
        data = {f'{name}:P1': [1., 2.] for name in ('WOPR', 'WWPR', 'WGPR')}
        data.update({f'{name}:P1': [50., np.nan] for name in ('WBHP', 'WTHP')})
        data.update({f'{name}:P1': [12., 13.] for name in ('WOPRH', 'WWPRH', 'WGPRH')})
        text = self.write(tmp_path, data)
        assert 'WCONPROD' not in text
        assert text.count('WCONHIST') == 2

    def test_without_history(self, tmp_path):
        text = self.write(tmp_path, {'WOPR:P1': [12., 13.], 'WBHP:P1': [100., 101.]})
        assert 'WCONHIST' not in text


def one(value, unit):
    return SimSeries([value], units=unit, name='A', index=[1])


def check(result, value, unit):
    assert np.ravel(values_of(result)) == pytest.approx(np.ravel(value))
    result_units = units_of(result)['A'] if isinstance(result, SimDataFrame) else result.units
    assert result_units == unit


class TestPercentages:
    """A percentage is a fraction in products, divisions and powers: 4 m * 50% is 2 m."""

    @pytest.mark.parametrize('kind', ['series', 'frame'])
    def test_products_and_divisions(self, kind):
        def make(value, unit):
            return one(value, unit) if kind == 'series' else frame({'A': [value]}, {'A': unit}, index=[1])

        check(make(4., 'm') * make(50., '%'), 2., 'm')
        check(make(50., '%') * make(4., 'm'), 2., 'm')
        check(make(4., 'm') / make(50., '%'), 8., 'm')
        check(make(4., 'm') // make(50., '%'), 8., 'm')
        check(make(50., '%') * make(50., '%'), 25., '%')
        check(make(50., '%') / make(25., '%'), 200., '%')
        check(make(4., 'm') * units(50, '%'), 2., 'm')
        check(make(50., '%') * units(4, 'm'), 2., 'm')
        check(units(4, 'm') * make(50., '%'), 2., 'm')
        check(units(4, 'm') / make(50., '%'), 8., 'm')
        check(make(50., '%') ** 2, 25., '%')
        check(1 / make(50., '%'), 200., '%')
        check(make(50., '%').inv(), 200., '%')
        check(make(50., '%') * 2, 100., '%')
        check(make(4., 'm') * make(0.5, 'fraction'), 2., 'm')

    def test_sum_and_comparisons(self):
        check(one(30., '%') + units(7, '%'), 37., '%')
        check(one(5., '%').__rsub__(units(70, '%')), 65., '%')
        for value in (7, 14, 28, 29, 55, 56, 57):  # value / 100 * 100 is not exactly the same
            assert (one(value, '%') == units(value, '%')).all()

    def test_missing_percentage_is_not_one_percent(self):
        result = SimSeries([4., 4.], units='m') * SimSeries([50., np.nan], units='%')
        assert values_of(result) == [2., 4.]

    def test_frame_by_series(self):
        df = frame({'A': [4.], 'B': [6.]}, {'A': 'm', 'B': '%'})
        assert values_of(df * SimSeries([50.], units='%', index=['x'])) == [[2., 3.]]

    def test_aggregations(self):
        df = frame({'A': [50., 50.], 'B': [2., 3.]}, {'A': '%', 'B': 'm'})
        assert df.prod().to_list() == pytest.approx([25., 6.])
        assert np.ravel(values_of(df.prod(axis=1))) == pytest.approx([1., 1.5])
        assert np.ravel(values_of(df[['A']].cumprod())) == pytest.approx([50., 25.])
        assert units_of(df.cumprod()) == {'A': '%', 'B': None}
        variance = frame({'A': [10., 20., 40.]}, {'A': '%'})
        assert variance.var().to_list() == pytest.approx([7 / 3])
        assert variance['A'].var().value == pytest.approx(0.07 / 3)
        assert values_of(variance.rolling(3).var())[-1] == pytest.approx([7 / 3])

    def test_slope(self):
        check(SimSeries([1., 2.], units='%', name='A', index_units='days').slope(), [1., 1.], '%/days')


class TestUnitFirst:
    def test_converted_to_the_first_unit(self):
        check(units(30, 'm') * one(7., 'ft2'), 30 * 7 * 0.3048 ** 2, 'm3')
        check(units(30, 'm') / one(7., 'ft2'), 30 / (7 * 0.3048 ** 2), 'm-1')
        check(one(7., 'ft2').__rfloordiv__(units(30, 'm')), 46., 'm-1')

    @needs_new_unyts
    def test_reciprocal_units(self):
        result = units(2, 'hour') / one(5., '1/day')
        assert values_of(result) == [0.4]
        assert result.units in ('hour*day', 'day*hour')

    @needs_new_unyts
    def test_density_is_not_assumed(self):
        with pytest.raises(NotImplementedError):
            units(2, 'kg') + one(3., 'm3')
        with pytest.raises(NotImplementedError):
            units(2, 'kg') - one(3., 'm3')
        assert values_of(units(2, 'kg') * one(3., 'm3')) == [6.]

    def test_module(self):
        check(one(1., 'ft').__rmod__(units(1, 'm')), 1 - 3 * 0.3048, 'm')
        check(one(7., 'ft').__rmod__(units(30, 'day')), 2., 'day')  # not compatible, as `series % unit`

    def test_nan_remains(self):
        result = units(4, 'm') * SimSeries([3., np.nan], units='m')
        assert result.iloc[0].value == 12 and np.isnan(values_of(result)[1])


class TestCompoundNames:
    @pytest.mark.parametrize('unit, other, expected', [
        pytest.param('stb', 'stb/day', ('day',), marks=needs_new_unyts),
        pytest.param('day', '1/day', ('day2',), marks=needs_new_unyts), ('m', 'stb/day', ('m/stb*day', 'm*day/stb')),
        ('ft3/day', 'ft/day', ('ft2',)), ('stb/day', 'stb/day', ('dimensionless',)),
        ('stb/day', 'sm3/day', ('dimensionless',))])
    def test_division(self, unit, other, expected):
        assert (one(4., unit) / one(2., other)).units in expected

    @pytest.mark.parametrize('unit, other, expected', [
        ('stb/day', 'day', ('stb',)), ('m2/s', 'm3/day', ('m5/s/day',)), ('kg/m3', 'm3', ('kg',))])
    def test_product(self, unit, other, expected):
        assert (one(4., unit) * one(2., other)).units in expected


class TestPowers:
    @pytest.mark.parametrize('exponent', [2, one(2, 'dimensionless'), units(2, 'dimensionless')])
    def test_exponent_without_units(self, exponent):
        check(one(4., 'm') ** exponent, 16., 'm2')

    def test_different_exponents(self):
        result = SimSeries([4., 2.], units='m') ** SimSeries([2., 3.])
        assert values_of(result) == [16., 8.]
        assert result.units == {0: 'm2', 1: 'm3'}


class TestAggregationUnits:
    def test_prod(self):
        series = SimSeries([1., np.nan, 3.], units='m', name='A')
        assert series.prod().units == 'm2'
        assert series.to_frame().prod().units in ('m2', {'A': 'm2'})
        rates = frame({'A': [1., 2., 3.]}, {'A': 'stb/day'})
        assert rates.prod().units in [name for u in ('stb3/day3', '(stb/day)3') for name in (u, {'A': u})]

    def test_cumprod_has_no_units(self):
        result = SimSeries([1., 2., 3.], units='m').cumprod()
        assert values_of(result) == [1., 2., 6.]
        assert result.units is None or result.units == {}

    def test_rms_of_rows(self):
        result = frame({'A': [3.], 'B': [400.]}, {'A': 'm', 'B': 'cm'}).rms(axis=1)
        assert np.ravel(values_of(result)) == pytest.approx([12.5 ** 0.5])
        assert result._units_list() == ['m']

    @pytest.mark.parametrize('unit', ['m', 'stb'])
    def test_slope(self, unit):
        by_days = SimSeries([1., 2., 3.], units=unit, name='A', index_units='days')
        check(by_days.slope(), [1.] * 3, unit + '/days')
        dates = pd.date_range('2020-01-01', periods=3, name='DATE')
        by_date = SimSeries([1., 2., 3.], units=unit, name='A', index=dates)
        check(by_date.slope(), [1.] * 3, unit + '/days')
        assert by_date.to_frame().slope()._units_list() == [unit + '/days']

    def test_slope_against_a_length(self):
        series = SimSeries([1., 2., 3.], units='m', name='A', index_units='ft')
        assert values_of(series.slope()) == pytest.approx([1 / 0.3048] * 3)

    @pytest.mark.parametrize('method, expected', [('trapz', [0., 1.5, 4.]), ('const', [0., 1., 3.])])
    def test_integrate_with_decimal_index(self, method, expected):
        series = SimSeries([1., 2., 3.], units='m', name='A', index=[1., 2., 3.], index_units='days')
        check(series.integrate(method), expected, 'm*days')


class TestScheduleModes(TestScheduleHistory):
    @pytest.mark.parametrize('vector', ['WLPRH', 'WVPRH', 'WTHPH'])
    def test_history_that_can_not_be_written(self, tmp_path, vector):
        with pytest.raises(ValueError, match=vector):
            self.write(tmp_path, {vector + ':P1': [100., 101.]})
        assert not (tmp_path / 'wells.sch').exists()

    def test_never_controlled_by_thp(self, tmp_path):
        text = self.write(tmp_path, {'WOPRH:P1': [12., np.nan], 'WTHPH:P1': [10., 11.]})
        assert ' THP ' not in text
        assert text.count('WCONHIST') == 1

    @pytest.mark.parametrize('gas, mode', [(100 * 1700., 'ORAT'), (100 * 1800., 'GRAT')])
    def test_gas_oil_ratio_in_the_units_of_the_dictionary(self, tmp_path, gas, mode):
        path = tmp_path / 'wells.sch'
        df = frame({'WOPR:P1': [100.], 'WGPR:P1': [gas]}, {'WOPR:P1': 'sm3/day', 'WGPR:P1': 'sm3/day'},
                   index=pd.DatetimeIndex(['2020-01-01']))
        write_schedule(df, str(path), units={'WOPR': 'sm3/day', 'WGPR': 'sm3/day'})
        assert f'P1 OPEN {mode} 100 ' in path.read_text()


class TestReciprocal:
    def test_series(self):
        series = SimSeries([50000., 10.], units='scf/stb', name='A')
        check(series.reciprocal(), [0.00002, 0.1], 'stb/scf')
        check(SimSeries([50.], units='%', name='A').reciprocal(), [200.], '%')
        assert series.reciprocal().name == 'A'

    def test_frame(self):
        df = frame({'A': [4., 2.], 'B': [50., 10.]}, {'A': 'm/s', 'B': '%'})
        for result in (df.reciprocal(), 1 / df, df.inv()):
            assert values_of(result) == [[0.25, 200.], [0.5, 1000.]]
            assert units_of(result) == {'A': 's/m', 'B': '%'}


class TestSumOfDifferentQuantities:
    @pytest.fixture
    def length(self):
        return SimSeries([4., 5.], units='m', name='L', index_units='days')

    @pytest.fixture
    def mass(self):
        return SimSeries([1., 2.], units='kg', name='W', index_units='days')

    @staticmethod
    def check_frame(result, values, units_, index_units='days'):
        assert type(result) is SimDataFrame
        assert values_of(result) == values
        assert units_of(result) == units_
        assert result.index_units == index_units

    def test_like_unyts(self, length, mass):
        assert [str(part) for part in units(4, 'm') + units(1, 'kg')] == ['4_m', '1_kg']
        self.check_frame(length + mass, [[4., 1.], [5., 2.]], {'L': 'm', 'W': 'kg'})

    def test_subtraction(self, length, mass):
        self.check_frame(length - mass, [[4., -1.], [5., -2.]], {'L': 'm', 'W': 'kg'})

    def test_order_of_the_reflected_operators(self, length, mass):
        self.check_frame(length.__radd__(mass), [[1., 4.], [2., 5.]], {'W': 'kg', 'L': 'm'})
        self.check_frame(length.__rsub__(mass), [[1., -4.], [2., -5.]], {'W': 'kg', 'L': 'm'})

    def test_names(self, length, mass):
        assert list((length + mass.rename('L')).columns) == ['L_x', 'L_y']
        assert list((SimSeries([1.], units='m') + SimSeries([1.], units='kg')).columns) == ['m', 'kg']

    @needs_new_unyts  # 1.0.1 converts a ratio to the swapped one
    def test_swapped_ratios(self):
        gor, ogr = SimSeries([10.], units='scf/stb', name='GOR'), SimSeries([1.], units='stb/scf', name='OGR')
        self.check_frame(gor + ogr, [[10., 1.]], {'GOR': 'scf/stb', 'OGR': 'stb/scf'}, None)

    def test_index(self, length):
        hours = SimSeries([7., 8.], units='kg', name='W', index=[24., 48.], index_units='hours')
        result = length + hours
        assert list(result.index) == [0, 1, 2]
        assert np.array_equal(values_of(result), [[4., np.nan], [5., 7.], [np.nan, 8.]], equal_nan=True)
        assert values_of(length.add(hours, fill_value=0)) == [[4., 0.], [5., 7.], [0., 8.]]
        assert values_of(length.sub(hours, fill_value=1)) == [[4., -1.], [5., -7.], [1., -8.]]

    def test_same_quantity_is_still_a_series(self, length):
        feet = SimSeries([1.], units='ft', name='F', index=[1], index_units='days')
        check(length + feet, [4., 5.3048], 'm')
        check(length + 1, [5., 6.], 'm')

    def test_one_column_can_not_be_two(self, length, mass, lengths):
        with pytest.raises(NotImplementedError, match='m and kg'):
            lengths - frame({'A': [1., 2.]}, {'A': 'kg'})
        by_item = SimSeries([1., 2.], index=['a', 'b'], units={'a': 'm', 'b': 'kg'})
        with pytest.raises(NotImplementedError, match='m and kg'):
            by_item + SimSeries([1., 2.], index=['a', 'b'], units='kg')

    def test_more_than_two(self, length, mass):
        time = SimSeries([7., 8.], units='s', name='T', index_units='days')
        in_cm = SimSeries([100., 200.], units='cm', name='C', index_units='days')
        self.check_frame(length + mass + length, [[8., 1.], [10., 2.]], {'L': 'm', 'W': 'kg'})
        self.check_frame(length + mass + in_cm, [[5., 1.], [7., 2.]], {'L': 'm', 'W': 'kg'})
        self.check_frame(length + mass - length, [[0., 1.], [0., 2.]], {'L': 'm', 'W': 'kg'})
        expected = {'L': 'm', 'W': 'kg', 'T': 's'}
        self.check_frame(sum([length, mass, length, time]), [[8., 1., 7.], [10., 2., 8.]], expected)
        self.check_frame(length + mass - time, [[4., 1., -7.], [5., 2., -8.]], expected)

    def test_frame_as_second_operand(self, length, mass):
        self.check_frame(length + (length + mass), [[8., 1.], [10., 2.]], {'L': 'm', 'W': 'kg'})
        self.check_frame(length - (length + mass), [[0., -1.], [0., -2.]], {'L': 'm', 'W': 'kg'})

    def test_with_a_unit(self, length, mass):
        both, names = length + mass, {'L': 'm', 'W': 'kg'}
        self.check_frame(both + units(4, 'm'), [[8., 1.], [9., 2.]], names)
        self.check_frame(units(4, 'm') + both, [[8., 1.], [9., 2.]], names)
        self.check_frame(both - units(4, 'm'), [[0., 1.], [1., 2.]], names)
        self.check_frame(units(4, 'm') - both, [[0., -1.], [-1., -2.]], names)
        with pytest.raises(NotImplementedError):
            both + units(1, 's')

    def test_a_single_row(self):
        length, mass = SimSeries([4.], units='m', name='L'), SimSeries([1.], units='kg', name='W')
        self.check_frame(length + mass + length, [[8., 1.]], {'L': 'm', 'W': 'kg'}, None)

    def test_rows_of_the_third(self, length, mass):
        hours = SimSeries([7., 8.], units='m', name='H', index=[24., 48.], index_units='hours')
        result = length + mass + hours
        assert list(result.index) == [0, 1, 2]
        assert np.array_equal(values_of(result), [[4., 1.], [12., 2.], [8., np.nan]], equal_nan=True)
        assert values_of((length + mass).add(hours, fill_value=0)) == [[4., 1.], [12., 2.], [8., 0.]]

    def test_column_without_units(self, mass):
        df = frame({'L': [4., 5.], 'N': [1., 2.]}, {'L': 'm'}, index_units='days')
        self.check_frame(df + mass, [[4., 1., 1.], [5., 2., 2.]], {'L': 'm', 'N': None, 'W': 'kg'})

    def test_repeated_name(self, length, mass):
        time = SimSeries([7., 8.], units='s', name='W', index_units='days')
        assert units_of(length + mass + time) == {'L': 'm', 'W': 'kg', 'W_3': 's'}

    def test_in_place(self, length, mass):
        total = length.copy()
        total += mass
        self.check_frame(total, [[4., 1.], [5., 2.]], {'L': 'm', 'W': 'kg'})
        total += SimSeries([7., 8.], units='s', name='T', index_units='days')
        total -= length
        self.check_frame(total, [[0., 1., 7.], [0., 2., 8.]], {'L': 'm', 'W': 'kg', 'T': 's'})


def test_cmg_ton_is_the_short_one():
    from simpandas.readers.sr3 import _unit_from_dimensionality
    from simpandas.writers.sr3 import _UnitBook
    names = {1: 'day', 7: 'ton'}
    assert _unit_from_dimensionality('7|', names) == 'USton'
    assert _unit_from_dimensionality('7|-1|', names) == 'USton/day'
    assert _unit_from_dimensionality('7|', {7: 'tonne'}) == 'tonne'
    assert units(1, 'USton').to('kg').value == pytest.approx(907.18474)
    book = _UnitBook({7: 'ton'})
    assert book.code_for_unit('USton') == ('7|', 'USton')
    code, _ = book.code_for_unit('ton')  # the long one
    assert book.by_index[int(code.strip('|'))] == 'long-ton'


class TestNamedMethods:
    """``x.radd(y)``, ``x.multiply(y)``... follow the same rules as the operators."""
    METER, FOOT = SimSeries([4., 2.], units='m', name='A'), SimSeries([1., 5.], units='ft', name='A')
    OPERATORS = {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul, 'truediv': operator.truediv,
                 'floordiv': operator.floordiv, 'mod': operator.mod, 'pow': operator.pow}

    @staticmethod
    def check_same(result, expected):
        assert type(result) is type(expected)
        assert np.allclose(np.asarray(result, dtype=float), np.asarray(expected, dtype=float), equal_nan=True)
        assert str(result.units) == str(expected.units)

    @pytest.mark.parametrize('as_frame', [False, True])
    @pytest.mark.parametrize('method', list(OPERATORS))
    def test_reflected(self, method, as_frame):
        first, last = (self.METER.sdf, self.FOOT.sdf) if as_frame else (self.METER, self.FOOT)
        self.check_same(getattr(last, f'r{method}')(first), self.OPERATORS[method](first, last))
        self.check_same(getattr(last, f'r{method}')(3), self.OPERATORS[method](3, last))

    def test_values(self):
        assert self.FOOT.radd(self.METER).tolist() == pytest.approx([4.3048, 3.524])
        assert self.FOOT.radd(self.METER).units == 'm'
        assert self.METER.rsub(units(1, 'ft')).units == 'ft'

    @pytest.mark.parametrize('alias, method', [('subtract', 'sub'), ('multiply', 'mul'), ('divide', 'truediv'),
                                               ('rdiv', 'rtruediv')])
    def test_alias(self, alias, method):
        self.check_same(getattr(self.METER, alias)(self.FOOT), getattr(self.METER, method)(self.FOOT))
        self.check_same(getattr(self.METER.sdf, alias)(self.FOOT.sdf), getattr(self.METER.sdf, method)(self.FOOT.sdf))

    def test_divmod(self):
        for quotient, remainder in (divmod(self.METER, self.FOOT), self.METER.divmod(self.FOOT),
                                    self.FOOT.rdivmod(self.METER)):
            self.check_same(quotient, self.METER // self.FOOT)
            self.check_same(remainder, self.METER % self.FOOT)

    def test_fill_value(self):
        left, right = SimSeries([1., None], units='m'), SimSeries([None, 2.], units='m')
        assert right.rsub(left, fill_value=5).tolist() == [-4., 3.]
        assert np.isnan(right.rsub(left)).all()
        assert left.rsub(5, fill_value=1).tolist() == [4., 4.]
        assert left.sdf.add(2, fill_value=0).iloc[:, 0].tolist() == [3., 2.]

    def test_axis(self):
        frame = SimDataFrame({'A': [1., 2.], 'B': [3., 4.]}, units={'A': 'm', 'B': 's'})
        rows = pd.Series([10., 100.])
        for result in (frame.multiply(rows, axis=0), frame.mul(rows, axis='index'), frame.rmul(rows, axis=0)):
            assert values_of(result) == [[10., 30.], [200., 400.]]
            assert units_of(result) == {'A': 'm', 'B': 's'}
        assert values_of(frame * pd.Series({'A': 10., 'B': 100.})) == [[10., 300.], [20., 400.]]

    def test_series_and_frame(self):
        frame = SimDataFrame({'A': [1., 2.], 'B': [4., 8.]}, units={'A': 'm', 'B': 's'})
        mass = SimSeries([8., 16.], units='kg', name='W')
        assert values_of(mass / frame) == [[8., 2.], [8., 2.]]
        assert units_of(mass / frame) == {'A': 'kg/m', 'B': 'kg/s'}
        assert units_of(mass * frame) == {'A': 'kg*m', 'B': 'kg*s'}
        assert values_of(SimSeries([1., 2.], units='m', name='A') < frame) == [[False, True], [False, True]]

    def test_percentage_as_exponent(self):
        result = 4 ** SimSeries([50.], units='%')
        assert result.tolist() == [2.]
        assert result.units is None or result.units == {}


class TestFramesWithOtherColumns:
    @staticmethod
    def frame(units_, *columns, **kwargs):
        return SimDataFrame(dict(zip(units_, columns)), units=units_, **kwargs)

    def test_sum(self):
        length, mass = self.frame({'L': 'm'}, [4., 5.]), self.frame({'W': 'kg'}, [1., 2.])
        assert values_of(length + mass) == [[4., 1.], [5., 2.]]
        assert units_of(length + mass) == {'L': 'm', 'W': 'kg'}
        assert values_of(length - mass) == [[4., -1.], [5., -2.]]
        assert units_of(sum([length, mass, length])) == {'L': 'm', 'W': 'kg'}
        assert values_of(sum([length, mass, length])) == [[8., 1.], [10., 2.]]

    @pytest.mark.parametrize('auto_append', [False, True])
    def test_some_columns_in_common(self, auto_append):
        left = self.frame({'L': 'm', 'T': 's'}, [4.], [3.], auto_append=auto_append)
        right = self.frame({'L': 'cm', 'W': 'kg'}, [100.], [1.])
        assert values_of(left + right) == [[5., 3., 1.]]
        assert units_of(left + right) == {'L': 'm', 'T': 's', 'W': 'kg'}

    def test_missing_rows(self):
        length, mass = self.frame({'L': 'm'}, [4., 5.]), self.frame({'W': 'kg'}, [1.])
        assert np.isnan((length + mass)['W'].iloc[1])
        assert values_of(length.add(mass, fill_value=0)) == [[4., 1.], [5., 0.]]

    def test_product(self):
        length, mass = self.frame({'L': 'm'}, [4., 6.]), self.frame({'W': 'kg'}, [1., 2.])
        assert values_of(length / mass) == [[4.], [3.]]
        assert units_of(length / mass) == {'L': 'm/kg'}
        with pytest.raises(NotImplementedError, match='common columns'):
            length * self.frame({'W': 'kg', 'T': 's'}, [1., 2.], [1., 2.])

    def test_names_with_a_common_side(self):
        options = {'name_separator': ':'}
        oil = self.frame({'WOPR:1': 'm', 'WOPR:2': 'm'}, [4.], [5.], **options)
        water = self.frame({'WWPR:2': 'cm', 'WWPR:3': 'm'}, [100.], [2.], **options)
        assert units_of(oil + water) == {'WOPR:1': 'm', 'WOPR+WWPR:2': 'm', 'WWPR:3': 'm'}
        assert values_of(oil + water) == [[4., 6., 2.]]
        assert units_of(oil * water) == {'WOPR:1': 'm', 'WOPR*WWPR:2': 'm2'}
        other = self.frame({'WWPR:3': 'm', 'WWPR:4': 'm'}, [1.], [2.], **options)
        assert units_of(oil + other) == {'WOPR:1': 'm', 'WOPR:2': 'm', 'WWPR:3': 'm', 'WWPR:4': 'm'}
        mass = self.frame({'WGMR:1': 'kg', 'WGMR:2': 'kg'}, [1.], [2.], **options)
        assert units_of(oil + mass) == {'WOPR:1': 'm', 'WOPR:2': 'm', 'WGMR:1': 'kg', 'WGMR:2': 'kg'}

    def test_rename_in_place(self):
        frame = self.frame({'L': 'm', 'W': 'kg'}, [4.], [1.])
        frame.rename(columns={'L': 'X'}, inplace=True)
        assert units_of(frame) == {'X': 'm', 'W': 'kg'}


class TestInPlace:
    OPERATORS = {'mul': 'm*kg', 'truediv': 'm/kg', 'floordiv': 'm/kg'}

    @pytest.mark.parametrize('as_frame', [False, True])
    @pytest.mark.parametrize('method', list(OPERATORS))
    def test_units(self, method, as_frame):
        length = SimSeries([4., 6.], units='m', name='L')
        length = length.sdf if as_frame else length
        mass = SimSeries([2., 3.], units='kg', name='W')
        expected = getattr(operator, method)(length, mass)
        result = getattr(operator, f'i{method}')(length, mass)
        assert result is length
        assert np.array_equal(np.asarray(result), np.asarray(expected))
        assert (units_of(result) == {'L': self.OPERATORS[method]}) if as_frame else \
            (result.units == self.OPERATORS[method] and result.name == 'L')

    def test_power(self):
        length = SimSeries([4., 6.], units='m')
        length **= 2
        assert (length.tolist(), length.units) == ([16., 36.], 'm2')

    def test_column(self):
        frame = SimDataFrame({'L': [4., 6.], 'W': [2., 3.]}, units={'L': 'm', 'W': 'kg'})
        column = frame['L']
        column *= frame['W']
        assert column.units == 'm*kg'
        assert values_of(frame) == [[4., 2.], [6., 3.]]  # it still is in m
        frame['L'] *= frame['W']
        assert values_of(frame) == [[8., 2.], [18., 3.]]
        assert units_of(frame) == {'L': 'm*kg', 'W': 'kg'}

    def test_same_units(self):
        length = SimSeries([4., 6.], units='m')
        same = length
        length += SimSeries([100., 200.], units='cm')
        assert same is length
        assert (length.tolist(), length.units) == ([5., 8.], 'm')

    def test_plain_frame(self):
        frame = SimDataFrame({'L': [4.]}, units={'L': 'm'})
        same = frame
        frame += pd.DataFrame({'L': [1.], 'X': [1.]})
        assert same is frame
        assert (values_of(frame), units_of(frame)) == ([[5.]], {'L': 'm'})
