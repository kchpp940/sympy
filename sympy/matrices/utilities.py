from __future__ import annotations

from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from typing import Callable, Iterable, Literal
    from sympy.core.expr import Expr

from contextlib import contextmanager
from threading import local

from sympy.core.function import expand_mul
from sympy.core.numbers import Float, Integer
from sympy.core.singleton import S


class DotProdSimpState(local):
    def __init__(self):
        self.state = None

_dotprodsimp_state = DotProdSimpState()

@contextmanager
def dotprodsimp(x):
    old = _dotprodsimp_state.state

    try:
        _dotprodsimp_state.state = x
        yield
    finally:
        _dotprodsimp_state.state = old

@overload
def _dotprodsimp(expr: Expr, withsimp: Literal[False] = False) -> Expr: ...
@overload
def _dotprodsimp(expr: Expr, withsimp: Literal[True]) -> tuple[Expr, bool]: ...

def _dotprodsimp(expr: Expr, withsimp: bool = False) -> Expr | tuple[Expr, bool]:
    """Wrapper for simplify.dotprodsimp to avoid circular imports."""
    from sympy.simplify.simplify import dotprodsimp as dps
    return dps(expr, withsimp=withsimp)


def _get_intermediate_simp(deffunc=lambda x: x, offfunc=lambda x: x,
        onfunc=_dotprodsimp, dotprodsimp=None):
    """Support function for controlling intermediate simplification. Returns a
    simplification function according to the global setting of dotprodsimp
    operation.

    ``deffunc``     - Function to be used by default.
    ``offfunc``     - Function to be used if dotprodsimp has been turned off.
    ``onfunc``      - Function to be used if dotprodsimp has been turned on.
    ``dotprodsimp`` - True, False or None. Will be overridden by global
                      _dotprodsimp_state.state if that is not None.
    """

    if dotprodsimp is False or _dotprodsimp_state.state is False:
        return offfunc
    if dotprodsimp is True or _dotprodsimp_state.state is True:
        return onfunc

    return deffunc # None, None


def _get_intermediate_simp_bool(default=False, dotprodsimp=None):
    """Same as ``_get_intermediate_simp`` but returns bools instead of functions
    by default."""

    return _get_intermediate_simp(default, False, True, dotprodsimp)


def _iszero(x: Expr) -> bool | None:
    """Returns True if x is zero."""
    return getattr(x, 'is_zero', None)


def _is_zero_after_expand_mul(x):
    """Tests by expand_mul only, suitable for polynomials and rational
    functions."""
    return expand_mul(x) == 0


def _simplify(expr: Expr) -> Expr:
    """ Wrapper to avoid circular imports. """
    from sympy.simplify.simplify import simplify
    return simplify(expr)


def _find_pivot_core(
        col: Iterable[Expr],
        iszerofunc: Callable[[Expr], bool | None] = _iszero,
        simpfunc: Callable[[Expr], Expr] | None = _simplify,
        *,
        check_numerical_pivot: bool = False,
        use_equals_test: bool = False,
        simplify_only_check_false: bool = False,
    ) -> tuple[int | None, Expr | None, bool, list[tuple[int, Expr]]]:
    """
    Unified core implementation for finding a suitable pivot in a column.
    
    This function is used internally by ``_find_reasonable_pivot`` and
    ``_find_reasonable_pivot_naive`` to avoid code duplication.

    Parameters
    ==========

    col : iterable
        A sequence of matrix column elements to search for a pivot.
    
    iszerofunc : callable, optional
        A function that tests if an expression is zero. Should return
        True/False/None (three-valued logic).
    
    simpfunc : callable or None, optional
        A function that simplifies expressions. If None, no simplification
        is attempted for indeterminate cases.
    
    check_numerical_pivot : bool, optional
        If True, columns consisting entirely of Float/Integer are treated
        as numerical columns and partial pivoting (selecting the element
        with largest absolute value) is performed.
    
    use_equals_test : bool, optional
        If True, perform a final pass using ``.equals(0)`` for expressions
        that remain indeterminate after simplification.
    
    simplify_only_check_false : bool, optional
        If True (naive behavior), after simplification only check if
        iszerofunc returns False for early return. All simplified values
        are added to newly_determined regardless of iszerofunc result.
        Also, possible_zeros is NOT updated after simplification, so
        "all zeros" check only uses PASS 1 results.
        
        If False (full behavior), after simplification update possible_zeros
        and check again if all are zero. Only add to newly_determined when
        iszerofunc returns True or False.

    Returns
    =======

    (pivot_offset, pivot_val, assumed_nonzero, newly_determined) : tuple
        - pivot_offset: index of the pivot, or None if no pivot found
        - pivot_val: (possibly simplified) value of the pivot
        - assumed_nonzero: True if pivot was assumed non-zero without proof
        - newly_determined: list of (index, value) pairs for elements
          that were simplified during the search
    """
    newly_determined: list[tuple[int, Expr]] = []
    col_list = list(col)

    if check_numerical_pivot:
        if all(isinstance(x, (Float, Integer)) for x in col_list) and any(
                isinstance(x, Float) for x in col_list):
            col_abs = [abs(x) for x in col_list]
            max_value = max(col_abs)
            if iszerofunc(max_value):
                if max_value != 0:
                    newly_determined = [(i, S.Zero) for i, x in enumerate(col_list) if x != 0]
                return (None, None, False, newly_determined)
            index = col_abs.index(max_value)
            return (index, col_list[index], False, newly_determined)

    possible_zeros: list[bool | None] = []
    indeterminates: list[tuple[int, Expr]] = []

    for i, x in enumerate(col_list):
        is_zero = iszerofunc(x)
        if is_zero == False:
            return (i, x, False, newly_determined)
        possible_zeros.append(is_zero)
        if is_zero is None:
            indeterminates.append((i, x))

    if all(possible_zeros):
        return (None, None, False, newly_determined)

    if simpfunc is None:
        i = possible_zeros.index(None)
        return (i, col_list[i], True, newly_determined)

    if simplify_only_check_false:
        for i, x in indeterminates:
            simped = simpfunc(x)
            if id(x) != id(simped):
                newly_determined.append((i, simped))
                if iszerofunc(simped) == False:
                    return (i, simped, False, newly_determined)
        
        i = possible_zeros.index(None)
        return (i, col_list[i], True, newly_determined)
    else:
        for i, x in indeterminates:
            simped = simpfunc(x)
            is_zero = iszerofunc(simped)
            if is_zero in (True, False):
                newly_determined.append((i, simped))
            if is_zero == False:
                return (i, simped, False, newly_determined)
            possible_zeros[i] = is_zero

        if all(possible_zeros):
            return (None, None, False, newly_determined)

        if use_equals_test:
            for i, x in enumerate(col_list):
                if possible_zeros[i] is not None:
                    continue
                if x.equals(S.Zero):
                    possible_zeros[i] = True
                    newly_determined.append((i, S.Zero))

            if all(possible_zeros):
                return (None, None, False, newly_determined)

        i = possible_zeros.index(None)
        return (i, col_list[i], True, newly_determined)
