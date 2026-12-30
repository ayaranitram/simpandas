# -*- coding: utf-8 -*-
"""
Unit bookkeeping shared by the SimSeries and SimDataFrame operators.

The conversions themselves are always done by ``unyts``; this module only
decides which unit an operand has to be converted to and which unit the
result carries.
"""

__version__ = '0.1.0'
__release__ = 20261229
__all__ = ['is_unitless', 'is_ratio', 'is_percent', 'by_hundred', 'unit_value', 'compatible', 'power_units',
           'units_operation', 'operand_units', 'operate_ratios', 'ratio_units', 'set_method_units', 'one_column',
           'other_quantity']

import re
from functools import lru_cache

from .lazy_unyts import convertible, unit_addition, unit_base_power, unit_division, unit_power, unit_product, \
    unitless_names

_COMPARISONS = ('==', '!=', '>=', '<=', '>', '<')

# they do not change the unit of a product, but their scales are different
_RATIOS = ('percentage', 'percent', 'perc', '%', '/100', 'fraction', 'ratio')


def is_ratio(unit) -> bool:
    """Return True when ``unit`` is a percentage or a fraction, that can be converted to each other."""
    return type(unit) is str and unit.strip(' ()').lower() in _RATIOS


def is_percent(unit) -> bool:
    """Return True when the values in ``unit`` are 100 times the fraction they represent."""
    return is_ratio(unit) and unit.strip(' ()').lower() not in ('fraction', 'ratio')


def by_hundred(values, power):
    """Multiply ``values`` by 100 raised to ``power``, dividing for the negative powers to be more precise."""
    return values if power == 0 else values * 100 ** power if power > 0 else values / 100 ** -power


def is_unitless(unit) -> bool:
    """Return True when ``unit`` does not describe a physical unit."""
    if type(unit) is not str:
        return True
    if is_ratio(unit):
        return False
    unit = unit.strip(' ()')
    return unit.lower() in ('', 'unitless', 'dimensionless', 'none') or unit in unitless_names or \
        unit.lower() in unitless_names


def unit_value(quantity, unit):
    """
    Return the number of ``quantity``, a ``unyts`` Unit, expressed in ``unit``.

    The ``value`` of a percentage in ``unyts`` is a fraction, 0.1 for 10%, but
    the columns in percentage contain 10.
    """
    value = quantity.value if quantity.units == unit else quantity.to(unit).value
    if not is_percent(unit):
        return value
    result = value * 100
    if isinstance(result, float):  # 0.07 * 100 is 7.000000000000001
        rounded = float(f'{result:.15g}')
        return rounded if rounded / 100 == value else result
    return result


@lru_cache(maxsize=None)
def _combines_parts() -> bool:
    """Return True if this version of unyts operates compound units part by part. The older ones give wrong names."""
    return unit_division('ft3/day', 'ft/day') == 'ft2'


def _is_compound(unit) -> bool:
    return any(c in unit for c in '*/()')


def _combine(unit_1, unit_2, sign):
    """
    Multiply (sign=1) or divide (sign=-1) the names of two units, adding the
    powers of the parts with the same name. Only for the older versions of unyts.
    """
    if any(c in unit_1 + unit_2 for c in '()^+'):
        return f"({unit_1}){'*' if sign == 1 else '/'}({unit_2})"
    powers = {}
    for unit, unit_sign in ((unit_1, 1), (unit_2, sign)):
        for operator, name, power in re.findall(r'([*/]?)([^*/]+?)(-?\d+(?:\.\d+)?)?(?=[*/]|$)', unit):
            power = float(power or 1) * unit_sign * (-1 if operator == '/' else 1)
            powers[name] = powers.get(name, 0) + power
    result = ''
    for name, power in sorted(powers.items(), key=lambda item: item[1] < 0):
        if power != 0:
            number = '' if abs(power) == 1 else f'{abs(power):g}'
            result += ('/' if power < 0 else '*' if result else '') + name.strip() + number
    return '1' + result if result.startswith('/') else result or 'dimensionless'


@lru_cache(maxsize=None)
def _has_use_density() -> bool:
    """Return True if this version of unyts accepts ``use_density``. The older ones return a false value or fail."""
    try:
        return bool(convertible('m', 'ft', use_density=False))
    except TypeError:
        return False


def compatible(unit_1, unit_2) -> bool:
    """
    Return True when both units measure the same quantity, so their values can
    be added or compared after converting one of them.

    ``unyts`` is able to convert volume to mass using a density, but that must
    be requested explicitly by the user (with ``.to``), never assumed by an operator.
    """
    if is_ratio(unit_1) != is_ratio(unit_2) and not is_unitless(unit_1) and not is_unitless(unit_2):
        return False  # unyts gives any unit to a fraction
    if _has_use_density():
        return bool(convertible(unit_1, unit_2, use_density=False))
    return bool(convertible(unit_1, unit_2))


def power_units(unit, power):
    """Return the unit of a quantity in ``unit`` raised to the number ``power``."""
    if is_unitless(unit) or is_ratio(unit):
        return unit
    power = float(power)
    power = int(power) if power.is_integer() else power
    if power == 0:
        return 'dimensionless'
    if power != 1 and _is_compound(unit) and not _combines_parts():
        return f'({unit}){power}'
    return unit_power(unit, power)


# results that count or rank items, or are relative to the standard deviation: they have no units
_WITHOUT_UNITS = ('count', 'size', 'nunique', 'rank', 'skew', 'kurt', 'kurtosis', 'corr', 'cumcount', 'ngroup')


def set_method_units(result, method):
    """
    Correct the units of ``result``, calculated by the pandas ``method``, when
    they are not the same as the units of the input. Returns ``result``.
    """
    if method not in _WITHOUT_UNITS + ('var',) or not hasattr(result, '_units_'):
        return result
    if method == 'var' and hasattr(result, '_scale_percent'):
        values = result.as_pandas()
        scaled = result._scale_percent(values, -1)  # (10%)2 is 1%
        if scaled is not values:
            result = result._class(data=scaled, **result.params_)

    def convert(unit):
        return power_units(unit, 2) if method == 'var' else None

    if hasattr(result, '_units_list'):
        result.set_units([convert(unit) for unit in result._units_list()])
    elif isinstance(result.units, dict):
        object.__setattr__(result, '_units_', {item: convert(unit) for item, unit in result.units.items()})
    else:
        object.__setattr__(result, '_units_', convert(result.units))
    return result


def other_quantity(unit, other_unit) -> bool:
    """Return True if the values in both units can't be added. A value without units can be added to any other."""
    if type(unit) is not str or type(other_unit) is not str or is_unitless(unit) or is_unitless(other_unit):
        return False
    return unit != other_unit and not compatible(unit, other_unit) and not compatible(other_unit, unit)


def one_column(result):
    """
    Return ``result``, the operation of one column or item, if it still is a
    single one. Adding units that are not compatible returns two columns, that
    can't replace the original one.
    """
    if result.ndim > 1:
        raise NotImplementedError("Not possible to add or subtract columns with not compatible units: " +
                                  " and ".join(str(unit) for unit in result._units_list()))
    return result


def units_operation(unit_1, unit_2, operation):
    """Return the unit resulting from ``unit_1 operation unit_2``."""
    if operation in ('+', '-'):
        return unit_addition(unit_1, unit_2)
    if operation in ('*', '/', '//'):
        sign = 1 if operation == '*' else -1
        if type(unit_1) is str and type(unit_2) is str and (_is_compound(unit_1) or _is_compound(unit_2)) and \
                not _combines_parts() and not any(is_unitless(u) or is_ratio(u) for u in (unit_1, unit_2)):
            # the second operand is converted if they are compatible
            return _combine(unit_1, unit_1 if compatible(unit_1, unit_2) else unit_2, sign)
        return unit_product(unit_1, unit_2) if sign == 1 else unit_division(unit_1, unit_2)
    if operation in ('**', '^'):
        return unit_power(unit_1, unit_2)
    if operation == '%':
        return unit_1
    if operation in _COMPARISONS:
        return 'unitless'
    raise ValueError("Unknown operation")


def operand_units(units, other_units, operation):
    """
    Return the unit the second operand must be converted to before operating
    on the raw values, or None if both units are not compatible.

    For products and divisions the operands only need the same base unit: in
    ``m * ft2`` the second operand has to be converted to ``m2``, because the
    result will be expressed in ``m3``.
    """
    if units == other_units or compatible(other_units, units):
        return units
    if operation in ('*', '/', '//') and not is_unitless(units) and not is_unitless(other_units):
        if any(c in units + other_units for c in '*/()'):
            return None
        base, _ = unit_base_power(units)
        other_base, other_power = unit_base_power(other_units)
        if base == other_base:
            return other_units
        if compatible(other_base, base):
            target = power_units(base, other_power)
            if compatible(other_units, target):
                return target
    return None


def operate_ratios(calculate, operation, values, other, unit, other_unit, result_unit, filled=False, is_fraction=False):
    """
    Return ``calculate(values, other)`` for a product or a division, using the
    percentages as fractions: 4 m * 50% is 2 m.

    Parameters
    ----------
    calculate : callable
        The operator, to be applied to the values.
    operation : str
        One of ``*``, ``/``, ``//`` and ``%``.
    values, other : Series or number
        The operands, already converted to ``unit`` and ``other_unit``.
    result_unit : str
        The unit of the result, that can be a percentage too.
    filled : bool
        True if ``calculate`` replaces the missing values by 1, that is not 1%.
    is_fraction : bool
        True if ``other`` is already a fraction, like the ``value`` of a ``unyts`` percentage.
    """
    first, last = int(is_percent(unit)), int(is_percent(result_unit))
    second = int(is_percent(other_unit) and not is_fraction)
    if not first and not second and not last:
        return calculate(values, other)
    if operation == '*' and filled:
        return by_hundred(calculate(by_hundred(values, -first), by_hundred(other, -second)), last)
    if operation in ('*', '/'):
        return by_hundred(calculate(values, other), last - first + (second if operation == '/' else -second))
    if operation == '//' and not is_unitless(other_unit):
        return by_hundred(calculate(by_hundred(values, second - first), other), last)
    if operation == '%' and not is_ratio(unit):
        return calculate(values, by_hundred(other, -second))
    return calculate(values, other)


def ratio_units(unit, x_units):
    """Return the unit of ``unit`` per ``x_units``, for values that are not converted. A percentage remains: %/day."""
    if is_unitless(x_units):
        return None if is_unitless(unit) else unit
    if is_ratio(unit):
        return f'{unit}/({x_units})' if _is_compound(x_units) else f'{unit}/{x_units}'
    unit = units_operation('dimensionless' if is_unitless(unit) else unit, x_units, '/')
    return None if is_unitless(unit) else unit
