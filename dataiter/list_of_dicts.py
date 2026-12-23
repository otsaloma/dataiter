# -*- coding: utf-8 -*-

# Copyright (c) 2019 Osmo Salomaa
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import copy
import csv
import dataiter
import itertools
import json
import operator
import pickle
import random
import sys

from attd import AttributeDict
from dataiter import deco
from dataiter import util

def itemgetter(*keys):
    # Like operator.itemgetter, but returning None for missing keys.
    extract = operator.itemgetter(*keys)
    def get(item):
        try:
            return extract(item)
        except KeyError:
            values = tuple(item.get(x) for x in keys)
            return values if len(keys) > 1 else values[0]
    return get

class ListOfDicts(list):

    """
    A class for data as a list of dicts.

    Most of the data-modifying methods return **shallow** copies, that is a new
    list of dicts that contains the same dict objects. To avoid surprises with
    modifying the same dicts in different objects, list of dicts marks the
    previous object "obsolete" upon returning a modified copy. Any attempted
    operations on the obsolete object will print a warning once per object.
    Usually, if you see this warning, you'll want to call :meth:`deepcopy` to
    create a new, completely independent object.

    List of dicts is a subclass of list. This means that if you need fast
    in-place methods instead of the regular ones that return shallow copies,
    you can use those from the list baseclass. A common example is appending
    items one by one in a for loop: instead of ``data = data.append(item)``,
    you can do ``list.append(data, item)``.

    Contained dicts are upon initialization converted to
    ``attd.AttributeDict``, which is a simple subclass of ``dict`` that
    provides attribute access to dict keys. This means that you can access keys
    as e.g. ``data[0].x`` in addition to ``data[0]["x"]``. In most cases,
    attribute access should be more convenient and is the way recommended by
    dataiter. You'll still need to use the bracket notation for any keys that
    are not valid identifiers, such as keys with spaces, or ones that conflict
    with dict methods, such as "items" or "pop". Note that assignment, e.g.
    ``data[0].pop = ...``, still sets the key, but ``data[0].pop`` gives the
    method.

    Items don't need to have the same keys. Methods that take keys as
    arguments, such as :meth:`sort` or :meth:`group_by`, treat missing keys the
    same as keys with value ``None``.

    https://github.com/otsaloma/attd
    """

    def __init__(self, dicts=(), *, as_is=False):
        """
        Return a new list of dicts.

        `dicts` is the data to hold, any kind of a sequence of dicts.

        `as_is` can be set to ``True`` to not convert the dicts to
        ``attd.AttributeDict``. This conversion can be skipped for a small
        speed gain if you know that `dicts` are already attribute dicts. Note
        that regular dicts will not work, the conversion needs to be done at
        some point.
        """
        with util.gc_paused():
            super().__init__(dicts if as_is else map(AttributeDict, dicts))
        self._group_keys = ()
        self._obsolete = False
        self._obsolete_warned = False
        self._predecessor = None

    @deco.new_from_generator
    def __add__(self, other):
        if not isinstance(other, ListOfDicts):
            raise TypeError("Not a ListOfDicts")
        yield from itertools.chain(self, other)

    def __copy__(self):
        return self._new(self)

    def __deepcopy__(self, memo=None):
        return self.__class__(map(copy.deepcopy, self), as_is=True)

    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        if ("obsolete" not in name and
            callable(value) and
            self._obsolete and
            not self._obsolete_warned):
            print("Warning: A successor has modified the shared dicts")
            self._obsolete_warned = True
        return value

    def __getitem__(self, index):
        # Needed so that slicing gives a ListOfDicts, not a list.
        value = super().__getitem__(index)
        return self._new(value) if isinstance(value, list) else value

    @deco.new_from_generator
    def __mul__(self, other):
        if not isinstance(other, int):
            raise TypeError("Multiplier not an integer")
        for i in range(other):
            yield from self

    def __repr__(self):
        return self.to_string()

    def __rmul__(self, other):
        return self.__mul__(other)

    def __setitem__(self, index, value):
        if not isinstance(value, AttributeDict):
            value = AttributeDict(value)
        return super().__setitem__(index, value)

    def __str__(self):
        return self.to_string()

    @deco.new_independent_from_generator
    def aggregate(self, **key_function_pairs):
        """
        Return group-wise calculated summaries.

        Usually aggregation is preceded by grouping, which can be conveniently
        written via method chaining as ``data.group_by(...).aggregate(...)``.

        In `key_function_pairs`, `function` receives as an argument a list of
        dicts object, a group-wise subset of all items. It can return any kind
        of value, it will end up as-is in the output.

        >>> from statistics import mean
        >>> data = di.read_json("data/listings.json")
        >>> data.group_by("hood").aggregate(n=len, price=lambda x: mean(x.pluck("price")))
        """
        by = self._group_keys
        if not by:
            if self:
                yield AttributeDict({k: f(self) for k, f in key_function_pairs.items()})
            return
        groups = self.unique(*by).select(*by).fill_missing_keys(**dict.fromkeys(by))
        extract = itemgetter(*by)
        items_by_group = {}
        for item in self:
            id = extract(item)
            items_by_group.setdefault(id, []).append(item)
        key_function_pairs = key_function_pairs.items()
        for group in groups.sort(**dict.fromkeys(by, 1)):
            id = extract(group)
            items = ListOfDicts(items_by_group[id])
            for key, function in key_function_pairs:
                group[key] = function(items)
            yield group

    @deco.new_from_generator
    def anti_join(self, other, *by):
        """
        Return items with no matches in `other`.

        `by` are keys, by which to look for matching items, or tuples of keys
        if the correspoding key differs between `self` and `other`. Items with
        missing values in `by`, i.e. ``None`` or missing keys, never match. If
        you need those to match, use e.g. :meth:`replace_na` before joining.

        >>> # All listings that don't have reviews
        >>> listings = di.read_json("data/listings.json")
        >>> reviews = di.read_json("data/listings-reviews.json")
        >>> listings.anti_join(reviews, "id")
        """
        by1, by2 = self._split_join_by(*by)
        other = other.drop_na(*by2)
        extract1 = itemgetter(*by1)
        extract2 = itemgetter(*by2)
        other_ids = set(map(extract2, other))
        for item in self:
            if extract1(item) not in other_ids:
                yield item

    @deco.new_from_generator
    def append(self, item):
        """
        Return list with `item` added to the end.

        >>> data = di.read_json("data/listings.json")
        >>> data = data.append(dict.fromkeys(data[0].keys()))
        >>> data.tail()
        """
        if not isinstance(item, AttributeDict):
            item = AttributeDict(item)
        yield from itertools.chain(self, [item])

    def clear(self):
        """
        Return list with all items removed.

        >>> data = di.read_json("data/listings.json")
        >>> data.clear()
        """
        return self._new([])

    def copy(self):
        """
        Return a shallow copy.
        """
        return self.__copy__()

    def count(self, *keys):
        """
        Return item counts grouped by `keys`.

        The count key is always "n". If `keys` include "n", that key is
        renamed by appending underscores, e.g. ``"n_"``.

        >>> data = di.read_json("data/listings.json")
        >>> data.count("hood")
        """
        to_from_pairs = {"n": "_n_"}
        if "n" in keys:
            name = "n_"
            while name in keys: name += "_"
            to_from_pairs[name] = "n"
        return self.group_by(*keys).aggregate(_n_=len).rename(**to_from_pairs)

    def deepcopy(self):
        """
        Return a deep copy.
        """
        return self.__deepcopy__()

    @deco.new_from_generator
    def drop_na(self, *keys):
        """
        Return list without items that have missing values in `keys`.

        If `keys` not given, use all keys found in any item.

        >>> data = di.read_json("data/listings.json")
        >>> data.drop_na("sqft")
        """
        keys = keys or list(self.keys())
        for item in self:
            if not any(item.get(x, None) is None for x in keys):
                yield item

    @classmethod
    def expand_grid(cls, **key_value_pairs):
        """
        Return a new list of dicts with all combinations of values.

        Items are ordered so that the first key varies the slowest. A common
        use is completing data to include missing combinations by following up
        with a :meth:`left_join`.

        >>> data = di.read_json("data/listings.json")
        >>> stat = data.group_by("hood", "guests").aggregate(n=len)
        >>> hoods = sorted(set(stat.pluck("hood")))
        >>> guests = sorted(set(stat.pluck("guests")))
        >>> grid = di.ListOfDicts.expand_grid(hood=hoods, guests=guests)
        >>> grid.left_join(stat, "hood", "guests")
        """
        keys = list(key_value_pairs)
        return cls(dict(zip(keys, x)) for x in itertools.product(*key_value_pairs.values()))

    @deco.new_from_generator
    def extend(self, other):
        """
        Return list with items from `other` added to the end.

        >>> data = di.read_json("data/listings.json")
        >>> data = data.extend([dict.fromkeys(data[0].keys())])
        >>> data.tail()
        """
        if not isinstance(other, self.__class__):
            other = self.__class__(other)
        yield from itertools.chain(self, other)

    @deco.obsoletes
    @deco.new_from_generator
    def fill_missing_keys(self, **key_value_pairs):
        """
        Return list with missing keys added.

        If `key_value_pairs` not given, fill all missing keys with ``None``.
        See also :meth:`replace_na`.

        >>> data = di.read_json("data/listings.json")
        >>> data = data.fill_missing_keys(price=None)
        >>> data = data.fill_missing_keys()
        """
        if not key_value_pairs:
            key_value_pairs = dict.fromkeys(self.keys(), None)
        key_value_pairs = key_value_pairs.items()
        for item in self:
            for key, value in key_value_pairs:
                if key not in item:
                    item[key] = value
            yield item

    @deco.new_from_generator
    def filter(self, function=None, **key_value_pairs):
        """
        Return items that match condition.

        Filtering can be done by `function`, `key_value_pairs` or both, in
        which case items must match all conditions. `function` receives an
        individual item as its argument and returns ``True`` or ``False``.
        `key_value_pairs` are a shorthand to check against a fixed value, or
        if `value` is a sequence, such as a list, against any of its elements.
        See the example below of equivalent filtering all three ways.

        >>> data = di.read_json("data/listings.json")
        >>> data.filter(lambda x: x.hood == "Manhattan" and x.guests == 2)
        >>> data.filter(hood="Manhattan", guests=2)
        """
        matches = self._match_pairs(key_value_pairs) if key_value_pairs else itertools.repeat(True)
        for item, match in zip(self, matches):
            if match and (function is None or function(item)):
                yield item

    @deco.new_from_generator
    def filter_out(self, function=None, **key_value_pairs):
        """
        Return items that don't match condition.

        `filter_out` is the inverse of :meth:`filter`, see it for details on
        the arguments, which are the same.

        >>> data = di.read_json("data/listings.json")
        >>> data.filter_out(lambda x: x.hood == "Manhattan")
        >>> data.filter_out(hood="Manhattan")
        """
        matches = self._match_pairs(key_value_pairs) if key_value_pairs else itertools.repeat(True)
        for item, match in zip(self, matches):
            if not (match and (function is None or function(item))):
                yield item

    @classmethod
    def from_json(cls, string, *, select=[], types={}, **kwargs):
        """
        Return a new list of dicts from JSON `string`.

        `select` is an optional key or glob pattern, or a list of such, to
        limit to, as in :meth:`.ListOfDicts.select`. `types` is an optional
        dict mapping keys to datatypes. `kwargs` are passed to ``json.load``.
        """
        data = string
        if isinstance(data, str):
            with util.gc_paused():
                data = json.loads(data, **kwargs)
        if not isinstance(data, list):
            raise TypeError("Not a list")
        keys = util.unique_keys(itertools.chain(*data)) if select or types else []
        if select:
            keys = util.glob_all(select, keys)
            data = [{k: item[k] for k in keys if k in item} for item in data]
        for key, type in types.items():
            if key not in keys:
                raise KeyError(key)
            for item in data:
                if key in item:
                    item[key] = type(item[key])
        return cls(data)

    def full_join(self, other, *by, multiple="first"):
        """
        Return list with matching items merged from `self` and `other`.

        `full_join` keeps all items from both lists, merging matching ones. If
        there are multiple matches, `multiple` determines which to use:
        ``"first"``, ``"last"`` or ``"all"``. Items of `other` not used are
        added after items of `self`. For items, for which matches are not found
        or not used, no keys are added.

        `by` are keys, by which to look for matching items, or tuples of keys
        if the correspoding key differs between `self` and `other`. Items with
        missing values in `by`, i.e. ``None`` or missing keys, never match. If
        you need those to match, use e.g. :meth:`replace_na` before joining.

        Keys other than `by` found in both `self` and `other` keep their values
        from `self` for items found in `self`. Rename such keys before joining
        if you need both.

        >>> listings = di.read_json("data/listings.json")
        >>> reviews = di.read_json("data/listings-reviews.json")
        >>> listings.full_join(reviews, "id")
        """
        bcounter = itertools.count(start=1)
        b = other.deepcopy().modify(_bid_=lambda x: next(bcounter))
        ab = self.deepcopy().left_join(b, *by, multiple=multiple)
        b = b.anti_join(ab, "_bid_")
        # For identifiers in by whose name differs in self and b,
        # rename and keep the variant found in self.
        by1, by2 = self._split_join_by(*by)
        renames = {k1: k2 for k1, k2 in zip(by1, by2) if k1 != k2}
        for item in b:
            for to, fm in renames.items():
                if fm in item and to not in renames.values():
                    item.pop(to, None)
        b = b.rename(**renames)
        return (ab + b).unselect("_bid_")

    @staticmethod
    def _get_join_matches(other, by2, multiple):
        if multiple not in ["first", "last", "all"]:
            raise ValueError(f"Bad {multiple=}")
        other = other.drop_na(*by2)
        extract2 = itemgetter(*by2)
        if multiple == "first":
            return {extract2(x): [x] for x in reversed(other)}
        if multiple == "last":
            return {extract2(x): [x] for x in other}
        matches = {}
        for item in other:
            matches.setdefault(extract2(item), []).append(item)
        return matches

    def group_by(self, *keys):
        """
        Return list with `keys` set for grouped operations.

        Supported grouped operations:

        * :meth:`aggregate`
        * :meth:`head`
        * :meth:`replace_na`
        * :meth:`tail`
        """
        data = self.copy()
        data._group_keys = tuple(keys)
        return data

    def _group_items(self):
        by = self._group_keys
        data = self.sort(**dict.fromkeys(by, 1))
        groups = itertools.groupby(data, key=lambda x: tuple(map(x.get, by)))
        return [list(group) for _, group in groups]

    def head(self, n=None):
        """
        Return the first `n` items.

        If `n` is negative, return all items except the last ``-n``. If the
        list is grouped, do the same for each group, ordered by group.

        >>> data = di.read_json("data/listings.json")
        >>> data.head(3)
        >>> # The most expensive listing in each neighbourhood
        >>> data.sort(price=-1).group_by("hood").head(1)
        """
        if n is None:
            n = dataiter.DEFAULT_PEEK_ITEMS
        if self._group_keys:
            return self._new([x for group in self._group_items() for x in group[:n]])
        n = min(len(self), n)
        return self._new(self[:n])

    @deco.obsoletes
    @deco.new_from_generator
    def inner_join(self, other, *by, multiple="first"):
        """
        Return list with matching items merged from `self` and `other`.

        `inner_join` keeps only items found in both lists, merging matching
        ones. If there are multiple matches, `multiple` determines which to
        use: ``"first"``, ``"last"`` or ``"all"``.

        `by` are keys, by which to look for matching items, or tuples of keys
        if the correspoding key differs between `self` and `other`. Items with
        missing values in `by`, i.e. ``None`` or missing keys, never match. If
        you need those to match, use e.g. :meth:`replace_na` before joining.

        Keys other than `by` found in both `self` and `other` keep their values
        from `self`. Rename such keys before joining if you need both.

        >>> listings = di.read_json("data/listings.json")
        >>> reviews = di.read_json("data/listings-reviews.json")
        >>> listings.inner_join(reviews, "id")
        """
        by1, by2 = self._split_join_by(*by)
        matches = self._get_join_matches(other, by2, multiple)
        extract1 = itemgetter(*by1)
        def merge(new, match):
            new.update({k: v for k, v in match.items() if k not in by2 and k not in new})
            return new
        for item in self:
            id = extract1(item)
            if id in matches:
                *rest, last = matches[id]
                for match in rest:
                    yield merge(AttributeDict(item), match)
                yield merge(item, last)

    @deco.new_from_generator
    def insert(self, index, item):
        """
        Return list with `item` inserted at `index`.

        >>> data = di.read_json("data/listings.json")
        >>> data = data.insert(0, dict.fromkeys(data[0].keys()))
        >>> data.head()
        """
        if not isinstance(item, AttributeDict):
            item = AttributeDict(item)
        for i in range(len(self)):
            if i == index:
                yield item
            yield self[i]

    def keys(self):
        """
        Return an iterator over unique keys in all items.

        >>> data = di.read_json("data/listings.json")
        >>> list(data.keys())
        """
        yield from dict.fromkeys(itertools.chain(*self))

    @deco.obsoletes
    @deco.new_from_generator
    def left_join(self, other, *by, multiple="first"):
        """
        Return list with matching items merged from `self` and `other`.

        `left_join` keeps all items in `self`, merging matching ones from
        `other`. If there are multiple matches, `multiple` determines which to
        use: ``"first"``, ``"last"`` or ``"all"``. For items, for which matches
        are not found, no keys are added.

        `by` are keys, by which to look for matching items, or tuples of keys
        if the correspoding key differs between `self` and `other`. Items with
        missing values in `by`, i.e. ``None`` or missing keys, never match. If
        you need those to match, use e.g. :meth:`replace_na` before joining.

        Keys other than `by` found in both `self` and `other` keep their values
        from `self`. Rename such keys before joining if you need both.

        >>> listings = di.read_json("data/listings.json")
        >>> reviews = di.read_json("data/listings-reviews.json")
        >>> listings.left_join(reviews, "id")
        """
        by1, by2 = self._split_join_by(*by)
        matches = self._get_join_matches(other, by2, multiple)
        extract1 = itemgetter(*by1)
        def merge(new, match):
            new.update({k: v for k, v in match.items() if k not in by2 and k not in new})
            return new
        for item in self:
            *rest, last = matches.get(extract1(item), [{}])
            for match in rest:
                yield merge(AttributeDict(item), match)
            yield merge(item, last)

    def map(self, function):
        """
        Apply `function` to each item in list.

        If `function` returns a dict, then the return value will be coerced to
        a :class:`ListOfDicts` instance, otherwise the return value will be a
        list of whatever `function` returns.

        >>> data = di.read_json("data/listings.json")
        >>> data.map(lambda x: (x.guests, x.price))[:3]
        """
        new = list(map(function, self))
        coerce = all(isinstance(x, dict) for x in new)
        return self.__class__(new) if coerce else new

    def _mark_obsolete(self):
        if isinstance(self._predecessor, ListOfDicts):
            self._predecessor._mark_obsolete()
        self._obsolete = True

    def _match_pairs(self, key_value_pairs):
        extract = itemgetter(*key_value_pairs.keys())
        if all(map(util.is_scalar, key_value_pairs.values())):
            values = tuple(key_value_pairs.values())
            values = values[0] if len(values) == 1 else values
            for item in self:
                yield extract(item) == values
            return
        scalars = {k: v for k, v in key_value_pairs.items() if util.is_scalar(v)}
        sequences = {k: list(v) for k, v in key_value_pairs.items() if not util.is_scalar(v)}
        for item in self:
            yield (all(item.get(k, None) == v for k, v in scalars.items()) and
                   all(item.get(k, None) in v for k, v in sequences.items()))

    @deco.obsoletes
    @deco.new_from_generator
    def modify(self, **key_function_pairs):
        """
        Return list with items modified.

        In `key_function_pairs`, `function` receives as an argument an
        individual item.

        >>> data = di.read_json("data/listings.json")
        >>> data.modify(price_per_guest=lambda x: x.price / x.guests)
        """
        key_function_pairs = key_function_pairs.items()
        for item in self:
            for key, function in key_function_pairs:
                item[key] = function(item)
            yield item

    @deco.obsoletes
    @deco.new_from_generator
    def modify_if(self, predicate, **key_function_pairs):
        """
        Return list with items matching `predicate` modified.

        `predicate` is a function that receives an individual item as argument
        and returns ``True`` to modify or ``False`` to not modify.

        In `key_function_pairs`, `function` receives as an argument an
        individual item.

        >>> data = di.read_json("data/listings.json")
        >>> data.modify_if(lambda x: x.sqft, price_per_sqft=lambda x: x.price / x.sqft)
        """
        key_function_pairs = key_function_pairs.items()
        for item in self:
            if predicate(item):
                for key, function in key_function_pairs:
                    item[key] = function(item)
            yield item

    def _new(self, dicts):
        new = self.__class__(dicts, as_is=True)
        new._predecessor = self
        return new

    def pluck(self, key, default=None):
        """
        Return a list of the values of `key` in all items.

        `default` is used for items in which `key` is not found.

        >>> data = di.read_json("data/listings.json")
        >>> data.pluck("id")[:10]
        """
        return [x.get(key, default) for x in self]

    def print(self, *, max_items=None):
        """
        Print list to ``sys.stdout``.

        This method does the same as calling Python's builtin ``print`` function,
        but since it's a method, you can use it at the end of a method chain
        instead of wrapping a ``print`` call around the whole chain.

        >>> di.read_json("data/listings.json").print()
        """
        print(self.to_string(max_items=max_items))

    print_ = print

    def print_memory_use(self):
        """
        Print memory use by key and total.

        >>> data = di.read_json("data/listings.json")
        >>> data.print_memory_use()
        """
        from dataiter import DataFrame
        mem = DataFrame()
        for key in self.keys():
            new = DataFrame(key=key)
            values = self.pluck(key)
            values_real = list(filter(None, values))
            first = values_real[0] if values_real else None
            total = sum(sys.getsizeof(x) for x in values)
            new.type = first.__class__.__name__
            new.item_size = int(round(total / len(values)))
            new.total_size = total
            mem = mem.rbind(new)
        new = DataFrame(key="TOTAL")
        new.type = "--"
        new.item_size = mem.item_size.sum()
        new.total_size = mem.total_size.sum()
        mem = mem.rbind(new)
        # Format sizes into sensible values for display.
        mem.item_size = [f"{x:.0f} B" for x in mem.item_size]
        mem.total_size = [f"{x/1024**2:,.0f} MB" for x in mem.total_size]
        mem.colnames = [x.upper() for x in mem.colnames]
        mem.print(max_rows=mem.nrow)

    def print_na_counts(self):
        """
        Print counts of missing values by key.

        Both keys entirely missing and keys with a value of ``None`` are
        considered missing.

        >>> data = di.read_json("data/listings.json")
        >>> data.print_na_counts()
        """
        counts = {k: sum(x.get(k, None) is None for x in self) for k in self.keys()}
        counts = {k: v for k, v in counts.items() if v > 0}
        if not counts:
            return print("No missing values")
        print("Missing counts:")
        for key, n in counts.items():
            pc = 100 * n / len(self)
            print(f"... {key}: {n} ({pc:.1f}%)")

    @classmethod
    def read_csv(cls, path, *, encoding="utf-8", sep=",", quote='"', skip=0, header=True, colnames=[], na=[], select=[], types={}):
        """
        Return a new list from CSV file `path`.

        Will automatically decompress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        `quote` is the character used to quote values, ``None`` to disable
        quoting. `skip` is the amount of lines to skip at the start of the
        file, before the header row, e.g. comments or metadata. `header` is
        whether the first row contains keys. `colnames` is an optional list of
        keys to use instead of those in the header row or, if there's no header
        row, instead of the default "a", "b", "c", etc. `na` is an optional
        string or list of strings to read as ``None``. `select` is an optional
        key or glob pattern, or a list of such, to limit to, as in
        :meth:`.ListOfDicts.select`, and `types` an optional dict mapping keys
        to datatypes, both using `colnames` if given.
        """
        na = {na} if isinstance(na, str) else set(na)
        quoting = csv.QUOTE_MINIMAL if quote else csv.QUOTE_NONE
        with util.xopen(path, "rt", encoding=encoding) as f:
            for i in range(skip):
                next(f, None)
            # Process row by row to not hold all fields of all rows in memory.
            rows = csv.reader(f, dialect="unix", delimiter=sep, quotechar=quote or None, quoting=quoting)
            first = next(rows, None)
            if first is None: return cls([])
            names = util.make_unique(first) if header else util.generate_colnames(len(first))
            if not header:
                rows = itertools.chain([first], rows)
            if colnames:
                if len(colnames) != len(names):
                    raise ValueError(f"Expected {len(colnames)} columns, got {len(names)}")
                names = list(colnames)
            if select:
                select = util.glob_all(select, names)
                indices = [names.index(x) for x in select]
                rows = ([row[i] for i in indices] for row in rows)
                names = select
            if na:
                rows = ([None if x in na else x for x in row] for row in rows)
            for key in types:
                if key not in names:
                    raise KeyError(key)
            data = cls(dict(zip(names, x)) for x in rows)
            for key, type in types.items():
                for item in data:
                    if item.get(key) is not None:
                        item[key] = type(item[key])
            return data

    @classmethod
    def read_json(cls, path, *, encoding="utf-8", select=[], types={}, **kwargs):
        """
        Return a new list from JSON file `path`.

        Will automatically decompress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        `select` is an optional key or glob pattern, or a list of such, to
        limit to, as in :meth:`.ListOfDicts.select`. `types` is an optional
        dict mapping keys to datatypes. `kwargs` are passed to ``json.load``.
        """
        with util.xopen(path, "rt", encoding=encoding) as f:
            return cls.from_json(f.read(), select=select, types=types, **kwargs)

    @classmethod
    def read_jsonl(cls, path, *, encoding="utf-8", select=[], types={}, **kwargs):
        """
        Return a new list from JSON Lines file `path`.

        JSON Lines, also known as NDJSON, has one object per line. Will
        automatically decompress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        `select` is an optional key or glob pattern, or a list of such, to
        limit to, as in :meth:`.ListOfDicts.select`. `types` is an optional
        dict mapping keys to datatypes. `kwargs` are passed to ``json.loads``.
        """
        data = util.read_jsonl(path, encoding=encoding, select=select, **kwargs)
        return cls.from_json(data, select=select, types=types)

    @classmethod
    def read_pickle(cls, path):
        """
        Return a new list from Pickle file `path`.

        Will automatically decompress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        """
        with util.xopen(path, "rb") as f:
            return cls(pickle.load(f))

    @deco.new_independent_from_generator
    def rename(self, function=None, /, **to_from_pairs):
        """
        Return items with keys renamed.

        `function` is an optional function to apply to all keys, e.g.
        ``str.lower``. `to_from_pairs` are applied after `function`, referring
        to keys by their new names.

        >>> data = di.read_json("data/listings.json")
        >>> data.rename(listing_id="id")
        >>> data.rename(str.upper)
        """
        renames = {v: k for k, v in to_from_pairs.items()}
        for item in self:
            keys = map(function, item.keys()) if function else item.keys()
            keys = [renames.get(x, x) for x in keys]
            if len(set(keys)) < len(keys):
                text = util.format_duplicate_renames(item.keys(), keys)
                raise ValueError(f"Duplicate keys after renaming: {text}")
            yield AttributeDict(zip(keys, item.values()))

    @deco.obsoletes
    @deco.new_from_generator
    def replace_na(self, **key_value_pairs):
        """
        Return list with missing values replaced.

        In `key_value_pairs`, missing values of `key`, i.e. ``None`` or missing
        keys, are replaced with `value`. `value` can also be
        :attr:`dataiter.PREVIOUS` or :attr:`dataiter.NEXT` to replace missing
        values with the previous or next non-missing value, i.e. to fill
        forward or backward. Missing values without such a value remain
        missing, chain both to fill those as well. If the list is grouped,
        these take values only from the same group. See also
        :meth:`fill_missing_keys`.

        >>> data = di.read_json("data/listings.json")
        >>> data.replace_na(sqft=0)
        >>> data = di.ListOfDicts([{"id": 1, "value": 1}, {"id": 1}, {"id": 2}, {"id": 2, "value": 5}])
        >>> data.group_by("id").replace_na(value=di.PREVIOUS)
        """
        groups = self._group_items() if self._group_keys else [self]
        for key, value in key_value_pairs.items():
            if callable(value):
                raise TypeError(f"Expected a value, got {type(value).__name__}")
            if value is dataiter.PREVIOUS or value is dataiter.NEXT:
                for group in groups:
                    found = None
                    for item in (group if value is dataiter.PREVIOUS else reversed(group)):
                        if item.get(key, None) is None:
                            if found is not None:
                                item[key] = found
                        else:
                            found = item[key]
            else:
                for item in self:
                    if item.get(key, None) is None:
                        item[key] = value
        yield from self

    @deco.new_from_generator
    def reverse(self):
        """
        Return items in reverse order.
        """
        yield from reversed(self)

    @deco.new_from_generator
    def sample(self, n=None):
        """
        Return randomly chosen `n` items.

        >>> data = di.read_json("data/listings.json")
        >>> data.sample(3)
        """
        if n is None:
            n = dataiter.DEFAULT_PEEK_ITEMS
        n = min(len(self), n)
        for i in sorted(random.sample(range(len(self)), n)):
            yield self[i]

    @deco.new_independent_from_generator
    def select(self, *keys):
        """
        Return items, keeping only `keys`.

        `keys` can include glob patterns, e.g. ``"price_*"``, which give
        matching keys in item order. Keys are included only once, which allows
        reordering, e.g. ``select("id", "*")`` moves "id" first.

        >>> data = di.read_json("data/listings.json")
        >>> data.select("id", "hood", "zipcode")
        >>> data.select("id", "*")
        """
        if not any(map(util.is_glob, keys)):
            for item in self:
                yield AttributeDict({x: item[x] for x in keys if x in item})
            return
        for item in self:
            found = dict.fromkeys(y for x in keys for y in util.glob(x, item))
            yield AttributeDict({x: item[x] for x in found})

    @deco.new_from_generator
    def semi_join(self, other, *by):
        """
        Return items with matches in `other`.

        `by` are keys, by which to look for matching items, or tuples of keys
        if the correspoding key differs between `self` and `other`. Items with
        missing values in `by`, i.e. ``None`` or missing keys, never match. If
        you need those to match, use e.g. :meth:`replace_na` before joining.

        >>> # All listings that have reviews
        >>> listings = di.read_json("data/listings.json")
        >>> reviews = di.read_json("data/listings-reviews.json")
        >>> listings.semi_join(reviews, "id")
        """
        by1, by2 = self._split_join_by(*by)
        other = other.drop_na(*by2)
        extract1 = itemgetter(*by1)
        extract2 = itemgetter(*by2)
        other_ids = set(map(extract2, other))
        for item in self:
            if extract1(item) in other_ids:
                yield item

    def sort(self, **key_dir_pairs):
        """
        Return items in sorted order.

        `key_dir_pairs` defines the sort order by key with `dir` being ``1``
        for ascending sort, ``-1`` for descending. Missing values are sorted
        last, regardless of `dir`.

        >>> data = di.read_json("data/listings.json")
        >>> data.sort(hood=1, zipcode=1)
        """
        data = self
        # Sort one key at a time to handle reverse and Nones correct.
        # https://stackoverflow.com/a/55866810
        for key, dir in list(key_dir_pairs.items())[::-1]:
            if dir not in [1, -1]:
                raise ValueError("dir should be 1 or -1")
            def sort_key(item):
                value = item.get(key)
                return ((value is None, value) if dir > 0 else
                        (value is not None, value))
            data = sorted(data, key=sort_key, reverse=dir < 0)
        return self._new(data)

    def split(self, *by):
        """
        Split list into groups and return a list of their indices.

        >>> data = di.ListOfDicts({"x": x} for x in [1, 2, 2, 3, 3, 3])
        >>> data.split("x")
        """
        extract = itemgetter(*by)
        indices_by_group = {}
        for i, item in enumerate(self):
            id = extract(item)
            indices_by_group.setdefault(id, []).append(i)
        return list(indices_by_group.values())

    def _split_join_by(self, *by):
        for x in by:
            if isinstance(x, str) or (isinstance(x, tuple) and len(x) == 2): continue
            raise TypeError(f"Expected key or tuple of two keys, got {x!r}")
        by1 = [x if isinstance(x, str) else x[0] for x in by]
        by2 = [x if isinstance(x, str) else x[1] for x in by]
        return by1, by2

    def tail(self, n=None):
        """
        Return the last `n` items.

        If `n` is negative, return all items except the first ``-n``. If the
        list is grouped, do the same for each group, ordered by group.

        >>> data = di.read_json("data/listings.json")
        >>> data.tail(3)
        >>> # The cheapest listing in each neighbourhood
        >>> data.sort(price=-1).group_by("hood").tail(1)
        """
        if n is None:
            n = dataiter.DEFAULT_PEEK_ITEMS
        if self._group_keys:
            return self._new([
                x for group in self._group_items()
                for x in (group[-n:] if n else [])])
        return self._new(self[-n:] if n else [])

    def _to_columns(self):
        return {k: self.pluck(k) for k in self.keys()}

    def to_data_frame(self):
        """
        Return list converted to a :class:`.DataFrame`.

        >>> data = di.read_json("data/listings.json")
        >>> data.to_data_frame()
        """
        from dataiter import DataFrame
        data = self._to_columns()
        return DataFrame(**data)

    def to_json(self, **kwargs):
        """
        Return list converted to a JSON string.

        `kwargs` are passed to ``json.dump``.

        >>> data = di.read_json("data/listings.json")
        >>> data.to_json()[:100]
        """
        kwargs.setdefault("default", str)
        kwargs.setdefault("ensure_ascii", False)
        kwargs.setdefault("indent", 2)
        return json.dumps(self, **kwargs)

    def to_pandas(self):
        """
        Return list converted to a ``pandas.DataFrame``.

        >>> data = di.read_json("data/listings.json")
        >>> data.to_pandas()
        """
        import pandas as pd
        return pd.DataFrame(self._to_columns())

    def to_string(self, *, max_items=None):
        """
        Return list as a string formatted for display.

        >>> data = di.read_json("data/listings.json")
        >>> data.to_string()
        """
        if max_items is None:
            max_items = dataiter.PRINT_MAX_ITEMS
        string = self._new(self[:max_items]).to_json()
        if max_items < len(self):
            string += f" ... {len(self)} items total"
        return string

    @deco.new_from_generator
    def unique(self, *keys):
        """
        Return unique items by `keys`, keeping the first of each.

        >>> data = di.read_json("data/listings.json")
        >>> data.unique("hood")
        """
        if not self: return
        if not keys:
            # If keys not given, use all common keys.
            keys = set(self[0])
            for item in self:
                keys &= set(item)
        found_ids = set()
        extract = itemgetter(*keys)
        for item in self:
            id = extract(item)
            if id not in found_ids:
                found_ids.add(id)
                yield item

    @deco.obsoletes
    @deco.new_from_generator
    def unselect(self, *keys):
        """
        Return items, dropping `keys`.

        `keys` can include glob patterns, e.g. ``"price_*"``.

        >>> data = di.read_json("data/listings.json")
        >>> data.unselect("guests", "sqft", "price")
        """
        globs = any(map(util.is_glob, keys))
        for item in self:
            found = [y for x in keys for y in util.glob(x, item)] if globs else keys
            for key in found:
                item.pop(key, None)
            yield item

    def write_csv(self, path, *, encoding="utf-8", header=True, sep=","):
        """
        Write list to CSV file `path`.

        Will automatically compress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        Zstandard (``.zst``, requires Python 3.14) is recommended as it's much
        faster than the others with a compression ratio close to gzip.
        """
        if not self:
            raise ValueError("Cannot write empty CSV file")
        # Take a superset of all keys.
        keys = list(self.keys())
        util.makedirs_for_file(path)
        with util.xopen(path, "wt", encoding=encoding) as f:
            writer = csv.DictWriter(f,
                                    keys,
                                    dialect="unix",
                                    delimiter=sep,
                                    quoting=csv.QUOTE_MINIMAL)

            if header:
                writer.writeheader()
            writer.writerows(self)

    def write_json(self, path, *, encoding="utf-8", **kwargs):
        """
        Write list to JSON file `path`.

        Will automatically compress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        Zstandard (``.zst``, requires Python 3.14) is recommended as it's much
        faster than the others with a compression ratio close to gzip. `kwargs`
        are passed to ``json.JSONEncoder``.
        """
        kwargs.setdefault("default", str)
        kwargs.setdefault("ensure_ascii", False)
        kwargs.setdefault("indent", 2)
        util.makedirs_for_file(path)
        with util.xopen(path, "wt", encoding=encoding) as f:
            encoder = json.JSONEncoder(**kwargs)
            for chunk in encoder.iterencode(self):
                f.write(chunk)
            f.write("\n")

    def write_jsonl(self, path, *, encoding="utf-8", **kwargs):
        """
        Write list to JSON Lines file `path`.

        JSON Lines, also known as NDJSON, has one object per line. Will
        automatically compress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        Zstandard (``.zst``, requires Python 3.14) is recommended as it's much
        faster than the others with a compression ratio close to gzip. `kwargs`
        are passed to ``json.JSONEncoder``.
        """
        kwargs.setdefault("default", str)
        kwargs.setdefault("ensure_ascii", False)
        util.makedirs_for_file(path)
        with util.xopen(path, "wt", encoding=encoding) as f:
            encoder = json.JSONEncoder(**kwargs)
            for item in self:
                f.write(encoder.encode(item))
                f.write("\n")

    def write_pickle(self, path):
        """
        Write list to Pickle file `path`.

        Will automatically compress if `path` ends in ``.bz2|.gz|.xz|.zst``.
        Zstandard (``.zst``, requires Python 3.14) is recommended as it's much
        faster than the others with a compression ratio close to gzip.
        """
        util.makedirs_for_file(path)
        with util.xopen(path, "wb") as f:
            out = [dict(x) for x in self]
            pickle.dump(out, f, pickle.HIGHEST_PROTOCOL)
