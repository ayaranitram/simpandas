# -*- coding: utf-8 -*-
"""
Units must follow the numbers: SimSeries and SimDataFrame operators,
aggregations, concat, merge and assignments.
"""
import numpy as np
import pandas as pd
import pytest
from unyts import units

from simpandas import SimDataFrame, SimSeries, concat


def frame(data, units_, **kwargs):
    return SimDataFrame(data, units=units_, **kwargs)


def series(data, unit, name='a', **kwargs):
    return SimSeries(data, units=unit, name=name, **kwargs)


def units_of(obj):
    return dict(zip(obj.columns, obj._units_list()))


@pytest.fixture
def lengths():
    return frame({'A': [1., 2.], 'B': [10., 20.]}, {'A': 'm', 'B': 'ft'})


class TestFrameWithUnit:
    def test_addition_converts_to_each_column(self, lengths):
        result = lengths + units(1, 'ft')
        assert result.values == pytest.approx(np.array([[1.3048, 11], [2.3048, 21]]))
        assert units_of(result) == {'A': 'm', 'B': 'ft'}

    def test_same_result_as_series(self, lengths):
        for operation in ('__add__', '__sub__', '__mul__', '__truediv__', '__radd__', '__rsub__', '__rtruediv__'):
            in_frame = getattr(lengths, operation)(units(2, 'ft'))
            in_series = getattr(lengths['A'], operation)(units(2, 'ft'))
            assert in_frame['A'].to_list() == pytest.approx(in_series.to_list())
            assert in_frame['A'].units == in_series.units

    def test_comparison_converts(self, lengths):
        result = lengths > units(4, 'ft')
        assert result.values.tolist() == [[False, True], [True, True]]
        assert units_of(result) == {'A': None, 'B': None}

    def test_not_compatible_addition_raises(self, lengths):
        with pytest.raises(NotImplementedError):
            lengths + units(1, 's')

    def test_columns_without_units(self):
        result = frame({'A': [1.], 'B': [1.]}, {'A': 'm', 'B': None}) + units(1, 'm')
        assert result.values.tolist() == [[2., 2.]]


class TestFrameWithSeries:
    def test_by_rows(self, lengths):
        result = lengths * series([2., 3.], 's')
        assert result.values.tolist() == [[2., 20.], [6., 60.]]
        assert units_of(result) == {'A': 'm*s', 'B': 'ft*s'}

    def test_by_rows_converts(self, lengths):
        result = lengths[['A']] + series([1., 1.], 'ft')
        assert result['A'].to_list() == pytest.approx([1.3048, 2.3048])

    def test_by_columns(self, lengths):
        result = lengths + SimSeries([1., 1.], index=['A', 'B'], units='ft')
        assert result.values == pytest.approx(np.array([[1.3048, 11], [2.3048, 21]]))


class TestOperators:
    def test_reflected_operators_do_not_modify_the_frame(self):
        a = frame({'WOPR:P1': [10., 20.]}, {'WOPR:P1': 'm'})
        b = frame({'WWPR:P1': [1., 1.]}, {'WWPR:P1': 'm'})
        expected = (a - b).values.tolist()
        assert expected == [[9.], [19.]]
        for reflected in (5 + a, 5 * a, 5 - a, 5 / a):
            assert reflected._reverse_ is False
            assert (a - b).values.tolist() == expected
        assert ((5 + a) - b).values.tolist() == [[14.], [24.]]

    def test_reflected_operators_do_not_modify_the_series(self):
        a = series([10.], 'm')
        5 + a
        with pytest.raises(Exception):
            'text' * (a * 1.5)
        assert a._reverse_ is False

    def test_numbers_keep_missing_values(self):
        a = series([np.nan, 2.], 'm')
        for result in (a + 5, a - 5, a * 2, 5 + a, 2 * a, a + units(1, 'm')):
            assert result.isna().to_list() == [True, False]

    def test_reflected_floor_division(self):
        result = 49 // series([49., 3., -2., np.nan], 'm')
        assert result.to_list()[:3] == [1, 16, -25]
        assert np.isnan(result.iloc[3])
        assert result.units == 'm-1'

    @pytest.mark.parametrize('power, unit', [(2, 'm2'), (2.0, 'm2'), (3, 'm3'), (0.5, 'm0.5'), (np.int64(2), 'm2')])
    def test_power(self, power, unit):
        assert (series([4.], 'm') ** power).units == unit
        assert units_of(frame({'A': [4.], 'B': [4.]}, {'A': 'm', 'B': None}) ** power) == {'A': unit, 'B': None}

    @pytest.mark.parametrize('other', ['ft', 'ft2', 'm2'])
    def test_product_and_division_are_consistent(self, other):
        in_feet, in_meters = series([2., 1.], other), series([2., 1.], other).to('m2' if '2' in other else 'm')
        a = series([3., 3.], 'm')
        assert (a * in_feet).to_numpy()[0] == pytest.approx((a * in_meters).to_numpy()[0])
        assert (a * units(2., other)).to_numpy()[0] == pytest.approx((a * in_meters).to_numpy()[0])
        assert (a / in_feet).to_numpy()[0] == pytest.approx((a / in_meters).to_numpy()[0])

    def test_methods_accept_numbers(self):
        a = series([1., 3.], 'm')
        assert a.gt(2).to_list() == [False, True]
        assert a.eq(3).to_list() == [False, True]
        assert a.lt(units(4, 'ft')).to_list() == [True, False]
        assert (a > 2).units == 'unitless'

    def test_comparison_with_precision(self):
        a = frame({'A': [1.04, 2.]}, {'A': 'm'})
        b = frame({'A': [1.01, 2.2]}, {'A': 'm'})
        assert a.eq1(b)['A'].to_list() == [True, False]
        assert a.eq1(1.0)['A'].to_list() == [True, False]
        assert a.gt0(1)['A'].to_list() == [False, True]


class TestAggregations:
    def test_rows_are_converted(self):
        a = frame({'A': [1.], 'B': [2.]}, {'A': 'm', 'B': 'ft'})
        assert a.max(axis=1).values.tolist() == [[1.]]
        assert a.min(axis=1).values[0, 0] == pytest.approx(0.6096)
        assert a.mean(axis=1).values[0, 0] == pytest.approx(0.8048)
        assert units_of(a.max(axis=1)) == {'.max': 'm'}
        total = a.sum(axis=1)
        assert total.as_pandas().iloc[0] == pytest.approx(1.6096)
        assert total.units == 'm'

    def test_not_compatible_rows_warn(self):
        a = frame({'A': [1.], 'B': [2.]}, {'A': 'm', 'B': 's'})
        for function in ('max', 'min', 'mean', 'sum'):
            with pytest.warns(UserWarning, match='not compatible units'):
                result = getattr(a, function)(axis=1)
            assert result.get_units_string() in ('unitless', None)

    @pytest.mark.parametrize('function', ['min', 'max', 'mean', 'median', 'mode', 'prod', 'quantile', 'std', 'sum', 'var'])
    def test_single_column(self, function):
        getattr(frame({'A': [1., 2.]}, {'A': 'm'}), function)(axis=1)

    def test_variance_has_squared_units(self, lengths):
        assert lengths.var().units == {'A': 'm2', 'B': 'ft2'}
        assert lengths[['A']].var().units == 'm2'
        assert units_of(lengths.var(axis=1)) == {'.var': 'm2'}

    def test_columns_keep_their_units(self):
        a = frame({'A': [1., 2.], 'B': [3., 4.]}, {'A': 'm', 'B': 's'})
        for function in ('max', 'min', 'mean', 'sum', 'std', 'median'):
            assert getattr(a, function)().units == {'A': 'm', 'B': 's'}

    def test_corrwith(self, lengths):
        assert lengths.corrwith(lengths).to_list() == pytest.approx([1, 1])


class TestConcatAndMerge:
    def test_concat_keeps_values_and_units(self, lengths):
        result = concat([lengths, lengths])
        assert result['B'].to_list() == [10., 20., 10., 20.]
        assert units_of(result) == {'A': 'm', 'B': 'ft'}

    def test_concat_converts_to_the_first_units(self):
        result = concat([frame({'A': [1.]}, {'A': 'm'}), frame({'A': [1.]}, {'A': 'ft'})])
        assert result['A'].to_list() == pytest.approx([1, 0.3048])
        assert units_of(result) == {'A': 'm'}

    def test_concat_partly_shared_columns(self):
        result = concat([frame({'A': [1.], 'B': [2.]}, {'A': 'm', 'B': 's'}),
                         frame({'B': [3.], 'C': [4.]}, {'B': 's', 'C': 'kg'})])
        assert units_of(result) == {'A': 'm', 'B': 's', 'C': 'kg'}

    def test_concat_by_columns(self):
        result = concat([frame({'A': [1.]}, {'A': 'm'}), pd.DataFrame({'X': [1.]}), frame({'A': [1.]}, {'A': 'ft'})],
                        axis=1)
        assert result._units_list() == ['m', None, 'ft']
        assert result.values.tolist() == [[1., 1., 1.]]

    def test_merge_and_join_keep_both_units(self):
        left = frame({'k': [1, 2], 'A': [1., 2.]}, {'A': 'm'})
        right = frame({'k': [2, 1], 'B': [1., 2.], 'A': [5., 6.]}, {'B': 'ft', 'A': 's'})
        assert units_of(left.merge(right, on='k')) == {'k': None, 'A_x': 'm', 'B': 'ft', 'A_y': 's'}
        joined = left[['A']].join(right[['B', 'A']], rsuffix='_r')
        assert units_of(joined) == {'A': 'm', 'B': 'ft', 'A_r': 's'}

    def test_merge_converts_the_keys(self):
        left = frame({'k': [1., 2.], 'A': [1., 2.]}, {'k': 'ft', 'A': 'm'})
        right = frame({'k': [12., 24.], 'B': [3., 4.]}, {'k': 'in', 'B': 's'})
        assert left.merge(right, on='k')['B'].to_list() == [3., 4.]

    @pytest.mark.parametrize('how, rows', [('outer', 3), ('inner', 1), ('left', 2), ('right', 2)])
    def test_series_merge_how(self, how, rows):
        result = series([1., 2.], 'm').merge(series([1., 2.], 's', 'b', index=[1, 2]), how=how)
        assert len(result) == rows
        assert units_of(result) == {'a': 'm', 'b': 's'}

    def test_operate_with_repeated_index(self):
        result = frame({'A': [0., 1.]}, {'A': 'm'}, index=[0, 0]) + frame({'A': [1., 1.]}, {'A': 'm'}, index=[0, 1])
        assert result.index.to_list() == [0, 0, 1]
        assert result['A'].to_list() == [1., 2., 1.]


class TestAssignment:
    def test_several_columns(self, lengths):
        lengths[['A', 'B']] = 0
        assert lengths.values.tolist() == [[0, 0], [0, 0]]
        assert units_of(lengths) == {'A': 'm', 'B': 'ft'}

    def test_several_columns_from_frame(self, lengths):
        lengths[['B', 'C']] = frame({'x': [1., 1.], 'y': [2., 2.]}, {'x': 's', 'y': 'kg'})
        assert units_of(lengths) == {'A': 'm', 'B': 's', 'C': 'kg'}

    def test_masks(self, lengths):
        lengths[lengths > 15] = 0
        assert lengths.values.tolist() == [[1, 10], [2, 0]]
        lengths[(lengths['A'] > 1).to_numpy()] = 5
        assert lengths.values.tolist() == [[1, 10], [5, 5]]
        lengths[lengths > 6] = units(1, 'm')
        assert lengths['B'].to_list() == pytest.approx([3.28084, 5])
        assert units_of(lengths) == {'A': 'm', 'B': 'ft'}

    def test_integer_column_names(self):
        a = frame({10: [1.], 20: [2.]}, {10: 'm', 20: 's'})
        a[30] = 5
        a[1] = series([1.], 'kg')
        assert units_of(a) == {10: 'm', 20: 's', 30: 'unitless', 1: 'kg'}

    def test_drop_missing_label_raises(self):
        a = frame({'A': [1., 2., 3.]}, {'A': 'm'}, index=['P1', 'P10', 'X'])
        with pytest.raises(KeyError):
            a.drop('P')
        with pytest.raises(KeyError):
            a.drop(5)
        assert a.drop('P1').index.to_list() == ['P10', 'X']


class TestFilterAndReshape:
    def test_column_and_filter(self, lengths):
        assert lengths[['A', 'B>5']]['A'].to_list() == [1., 2.]
        assert lengths[['A', 'B', 'B>15']].values.tolist() == [[2., 20.]]

    def test_pattern(self):
        a = frame({'WOPR:P1': [1., 5.], 'WOPR:P2': [0., 0.], 'WWPR:P1': [9., 9.]}, 
                  {'WOPR:P1': 'm', 'WOPR:P2': 'm', 'WWPR:P1': 'm'})
        assert a.filter('WOPR*>2').values.tolist() == [[5., 0., 9.]]
        assert a.filter('*:P2>=0 and WOPR:P1>2').values.tolist() == [[5., 0., 9.]]
        assert a.filter('WOPR:P1*2>9').values.tolist() == [[5., 0., 9.]]

    def test_column_with_quotes(self):
        assert len(frame({"it's": [1., 5.]}, {"it's": 'm'}).filter("\"it's\">2")) == 1

    def test_wrong_arguments(self, lengths):
        with pytest.raises(TypeError):
            lengths.filter('A>1', returnFilter=True)
        with pytest.raises(ValueError):
            lengths.filter('A>>1')

    def test_transpose(self, lengths):
        assert units_of(lengths.T.T) == {'A': 'm', 'B': 'ft'}
        assert lengths[['A']].T._units_list() == ['m', 'm']
        assert lengths.T._units_list() == [None, None]

    def test_melt_with_pandas_arguments(self):
        result = frame({'k': [1, 2], 'A': [1., 2.], 'B': [3., 4.]}, {'A': 'm', 'B': 'm'}).melt(id_vars='k')
        assert result.columns.to_list() == ['k', 'variable', 'value']
        assert result['k'].to_list() == [1, 2, 1, 2]
        assert units_of(result)['value'] == 'm'

    def test_squeeze_single_value(self):
        result = series([3.], 'm').squeeze()
        assert (result.value, result.unit) == (3., 'm')

    def test_to_not_compatible_units(self, lengths):
        assert lengths.to('kg').values.tolist() == lengths.values.tolist()


class TestUnitsOfOtherMethods:
    @pytest.mark.parametrize('method', ['count', 'nunique', 'skew', 'kurt'])
    def test_without_units(self, method):
        result = getattr(frame({'A': [1., 2., 4., 9.], 'B': [1., 2., 4., 8.]}, {'A': 'm', 'B': 'ft'}), method)()
        assert result.get_units_string() in ('unitless', None)

    def test_rank_has_no_units(self, lengths):
        assert units_of(lengths.rank()) == {'A': None, 'B': None}

    def test_grouped(self):
        a = frame({'A': [1., 2., 4., 9.]}, {'A': 'm'}, index=pd.date_range('2020-01-01', periods=4))
        by = [0, 0, 1, 1]
        for grouped in (a.groupby(by), a.resample('2D'), a.rolling(2)):
            assert units_of(grouped.var()) == {'A': 'm2'}
            assert units_of(grouped.agg('var')) == {'A': 'm2'}
            assert units_of(grouped.count()) == {'A': None}
            assert units_of(grouped.mean()) == {'A': 'm'}
        assert a['A'].groupby(by).var().units == 'm2'
        assert units_of(a.monthly('count')) == {'A': None}


class TestTimeCalculations:
    @pytest.fixture
    def rates(self):
        return frame({'Q': [2.] * 61}, {'Q': 'stb/day'}, index=pd.date_range('2020-01-01', periods=61, name='DATE'))

    def test_integrate_by_month(self, rates):
        result = rates.monthly('integrate')
        assert result['Q'].to_list() == [62., 58., 0.]
        assert units_of(result) == {'Q': 'stb'}
        assert rates['Q'].monthly('integrate').to_list() == [62., 58., 0.]
        assert rates.monthly('cumsum')['Q'].to_list() == [62., 120., 122.]

    @pytest.mark.parametrize('method', ['trapz', 'const', 'month', 'year'])
    def test_integrate_methods(self, rates, method):
        assert units_of(rates.integrate(method=method)) == {'Q': 'stb'}

    def test_differentiate(self, rates):
        assert rates.integrate().differentiate()['Q'].iloc[:-1].to_list() == [2.] * 60
        assert units_of(frame({'P': [1., 2.]}, {'P': 'psi*days'}, index=rates.index[:2]).differentiate()) == {'P': 'psi'}

    def test_without_index_units(self):
        a = frame({'Q': [1., 3.]}, {'Q': 'm'})
        assert units_of(a.integrate()) == {'Q': 'm'}
        assert units_of(a.differentiate()) == {'Q': 'm'}

    def test_slope(self):
        a = frame({'X': [1., 2., 3.], 'P': [2., 4., 6.]}, {'X': 'm', 'P': 'psi'})
        result = a.slope()
        assert result['slope_of_P'].to_list() == pytest.approx([2.] * 3)
        result = a.slope(x='X', y='P', window=2)
        assert units_of(result) == {'slope_of_P': 'psi/m'}


class TestSeriesMethods:
    def test_rename_items(self):
        result = series([1., 2.], 'm', index=['x', 'y']).rename({'x': 'p', 'y': 'q'})
        assert result.index.to_list() == ['p', 'q']
        assert result.units == 'm'

    def test_round_mode_and_diff(self):
        a = series([1.26, 3.], 'm')
        assert (a.round(1).to_list(), a.round(1).units) == ([1.3, 3.], 'm')
        assert a.mode().units == 'm'
        assert a.diff().to_list()[1] == pytest.approx(1.74)
        assert a.nunique() == 2

    def test_values_without_units_are_plain_numbers(self):
        a = SimDataFrame({'a': [1., 2.]})
        assert isinstance(a.mean()['a'], float)
        assert isinstance(a.std()['a'], float)

    def test_volume_is_not_added_to_mass(self):
        from simpandas.common.unit_operations import _has_use_density
        if not _has_use_density():
            pytest.skip('this version of unyts always uses the density')
        result = series([1.], 'm3') + series([1.], 'kg')
        assert result.units not in ('m3', 'kg')
        with pytest.raises(NotImplementedError):
            series([1.], 'm3') + units(1, 'kg')
