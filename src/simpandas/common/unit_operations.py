# -*- coding: utf-8 -*-
"""
Unit bookkeeping shared by the SimSeries and SimDataFrame operators.

The conversions themselves are always done by ``unyts``; this module only
decides which unit an operand has to be converted to and which unit the
result carries.
"""

__version__ = '0.1.0'
__release__ = 20261229
__all__ = ['is_unitless', 'compatible', 'power_units', 'units_operation', 'operand_units', 'set_method_units']

from functools import lru_cache

from .lazy_unyts import convertible, unit_addition, unit_base_power, unit_division, unit_power, unit_product, \
    unitless_names

_COMPARISONS = ('==', '!=', '>=', '<=', '>', '<')


def is_unitless(unit) -> bool:
    """Return True when ``unit`` does not describe a physical unit."""
    if type(unit) is not str:
        return True
    unit = unit.strip(' ()')
    return unit.lower() in ('', 'unitless', 'dimensionless', 'none') or unit in unitless_names or \
        unit.lower() in unitless_names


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
    if _has_use_density():
        return bool(convertible(unit_1, unit_2, use_density=False))
    return bool(convertible(unit_1, unit_2))


def power_units(unit, power):
    """Return the unit of a quantity in ``unit`` raised to the number ``power``."""
    if is_unitless(unit):
        return unit
    power = float(power)
    return unit_power(unit, int(power) if power.is_integer() else power)


# results that count or rank items, or are relative to the standard deviation: they have no units
_WITHOUT_UNITS = ('count', 'size', 'nunique', 'rank', 'skew', 'kurt', 'kurtosis', 'corr', 'cumcount', 'ngroup')


def set_method_units(result, method):
    """
    Correct the units of ``result``, calculated by the pandas ``method``, when
    they are not the same as the units of the input. Returns ``result``.
    """
    if method not in _WITHOUT_UNITS + ('var',) or not hasattr(result, '_units_'):
        return result

    def convert(unit):
        return power_units(unit, 2) if method == 'var' else None

    if hasattr(result, '_units_list'):
        result.set_units([convert(unit) for unit in result._units_list()])
    elif isinstance(result.units, dict):
        object.__setattr__(result, '_units_', {item: convert(unit) for item, unit in result.units.items()})
    else:
        object.__setattr__(result, '_units_', convert(result.units))
    return result


def units_operation(unit_1, unit_2, operation):
    """Return the unit resulting from ``unit_1 operation unit_2``."""
    if operation in ('+', '-'):
        return unit_addition(unit_1, unit_2)
    if operation == '*':
        return unit_product(unit_1, unit_2)
    if operation in ('/', '//'):
        return unit_division(unit_1, unit_2)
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
