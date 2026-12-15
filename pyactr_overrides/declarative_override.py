"""Indexed candidate selection for pyactr declarative retrieval."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Iterable

from pyactr import chunks, declarative, utilities

_ORIGINAL_SETITEM = None
_ORIGINAL_DELITEM = None


def _touch(memory: Any) -> None:
    memory._experimental_perf_revision = int(
        getattr(memory, "_experimental_perf_revision", 0)
    ) + 1


def _chunk_index_entries(chunk: Any) -> tuple[str, list[tuple[str, Any]]]:
    typename = str(getattr(chunk, "typename", ""))
    entries: list[tuple[str, Any]] = []
    try:
        for slot_name, raw_value in chunk:
            value = _slot_value(raw_value)
            if value is not None:
                entries.append((str(slot_name), value))
    except Exception:
        pass
    return typename, entries


def _index_is_current(memory: Any) -> bool:
    return getattr(memory, "_experimental_perf_index_revision", None) == int(
        getattr(memory, "_experimental_perf_revision", 0)
    )


def _index_add(memory: Any, chunk: Any) -> None:
    typename, entries = _chunk_index_entries(chunk)
    memory._experimental_perf_type_index.setdefault(typename, set()).add(chunk)
    slot_index = memory._experimental_perf_slot_index
    for key in entries:
        slot_index.setdefault(key, set()).add(chunk)


def _index_remove(memory: Any, chunk: Any) -> None:
    typename, entries = _chunk_index_entries(chunk)
    members = memory._experimental_perf_type_index.get(typename)
    if members is not None:
        members.discard(chunk)
    slot_index = memory._experimental_perf_slot_index
    for key in entries:
        members = slot_index.get(key)
        if members is not None:
            members.discard(chunk)
            if not members:
                slot_index.pop(key, None)


def indexed_setitem(self, key, time):
    """Store a chunk and keep the retrieval index up to date incrementally.

    Rebuilding the whole index after every adapter write made retrieval cost
    grow linearly with declarative memory and slowed long runs down. New
    chunks are now added to the existing index in O(slots).
    """
    if _ORIGINAL_SETITEM is None:
        raise RuntimeError("Declarative performance override was not initialized.")
    was_current = _index_is_current(self)
    is_new = key not in self
    _ORIGINAL_SETITEM(self, key, time)
    _touch(self)
    if was_current:
        if is_new:
            _index_add(self, key)
        self._experimental_perf_index_revision = self._experimental_perf_revision


def indexed_delitem(self, key):
    if _ORIGINAL_DELITEM is None:
        raise RuntimeError("Declarative performance override was not initialized.")
    was_current = _index_is_current(self)
    _ORIGINAL_DELITEM(self, key)
    _touch(self)
    if was_current:
        _index_remove(self, key)
        self._experimental_perf_index_revision = self._experimental_perf_revision


def _slot_value(value: Any) -> Any | None:
    try:
        split = utilities.splitting(value)
    except Exception:
        return None
    if split.variables or split.negvariables or split.negvalues:
        return None
    return split.values


def _ensure_index(
    memory: Any,
) -> tuple[dict[str, set[Any]], dict[tuple[str, Any], set[Any]]]:
    if _index_is_current(memory):
        return memory._experimental_perf_type_index, memory._experimental_perf_slot_index

    memory._experimental_perf_type_index = {}
    memory._experimental_perf_slot_index = {}
    for chunk in memory:
        _index_add(memory, chunk)
    memory._experimental_perf_index_revision = int(
        getattr(memory, "_experimental_perf_revision", 0)
    )
    return memory._experimental_perf_type_index, memory._experimental_perf_slot_index


def _candidates(memory: Any, query: Any, *, partial_matching: bool) -> Iterable[Any]:
    type_index, slot_index = _ensure_index(memory)
    typename = str(getattr(query, "typename", ""))
    candidates: set[Any] = set(type_index.get(typename, ()))
    if not candidates:
        # Conservative fallback protects custom models that intentionally rely
        # on pyactr's permissive cross-type matching behavior.
        candidates = set(memory)
    if partial_matching:
        return tuple(candidates)

    try:
        for slot_name, raw_value in query.removeunused():
            value = _slot_value(raw_value)
            if value is None:
                continue
            exact = slot_index.get((str(slot_name), value))
            if exact is None:
                return ()
            candidates.intersection_update(exact)
            if not candidates:
                return ()
    except Exception:
        return tuple(candidates)
    return tuple(candidates)


def indexed_retrieve(
    self,
    time,
    otherchunk,
    actrvariables,
    buffers,
    extra_tests,
    model_parameters,
):
    """Equivalent to pyactr 0.3.2 retrieval with an indexed candidate set."""
    model_parameters = model_parameters.copy()
    model_parameters.update(self.model_parameters)

    if actrvariables is None:
        actrvariables = {}
    try:
        mod_attr_val = {
            item[0]: utilities.check_bound_vars(
                actrvariables, item[1], negative_impossible=False
            )
            for item in otherchunk.removeunused()
        }
    except utilities.ACTRError as exc:
        raise utilities.ACTRError(
            f"Retrieving the chunk '{otherchunk}' is impossible; {exc}"
        ) from exc
    chunk_tobe_matched = chunks.Chunk(otherchunk.typename, **mod_attr_val)

    max_activation = float("-inf")
    retrieved = None
    partial = bool(model_parameters["partial_matching"])
    for chunk in _candidates(
        self.dm, chunk_tobe_matched, partial_matching=partial
    ):
        try:
            recently = extra_tests["recently_retrieved"]
            if recently is False or recently == "False":
                if self._DMBuffer__finst and chunk in self.recent:
                    continue
            elif self._DMBuffer__finst and chunk not in self.recent:
                continue
        except KeyError:
            pass

        if model_parameters["subsymbolic"]:
            activation_partial = 0
            if partial:
                activation_partial = chunk_tobe_matched.match(
                    chunk,
                    partialmatching=True,
                    mismatch_penalty=model_parameters["mismatch_penalty"],
                )
            elif not chunk_tobe_matched <= chunk:
                continue
            try:
                activation_base = utilities.baselevel_learning(
                    time,
                    self.dm[chunk],
                    model_parameters["baselevel_learning"],
                    model_parameters["decay"],
                    self.dm.activations.get(chunk),
                    optimized_learning=model_parameters["optimized_learning"],
                )
            except UnboundLocalError:
                continue
            if math.isnan(activation_base):
                raise utilities.ACTRError(
                    "The following chunk cannot receive base activation: "
                    f"{chunk}. One of its traces did not appear in the past."
                )
            activation_spreading = utilities.spreading_activation(
                chunk,
                buffers,
                self.dm,
                model_parameters["buffer_spreading_activation"],
                model_parameters["strength_of_association"],
                model_parameters["spreading_activation_restricted"],
                model_parameters["association_only_from_chunks"],
            )
            noise = utilities.calculate_instantaneous_noise(
                model_parameters["instantaneous_noise"]
            )
            activation = (
                activation_base
                + activation_spreading
                + activation_partial
                + noise
            )
            if utilities.retrieval_success(
                activation, model_parameters["retrieval_threshold"]
            ) and max_activation < activation:
                max_activation = activation
                self.activation = max_activation
                retrieved = chunk
                extra_time = utilities.retrieval_latency(
                    activation,
                    model_parameters["latency_factor"],
                    model_parameters["latency_exponent"],
                )
                if model_parameters["activation_trace"]:
                    print("(Partially) matching chunk:", chunk)
                    print("Base level learning:", activation_base)
                    print("Spreading activation", activation_spreading)
                    print("Partial matching", activation_partial)
                    print("Noise:", noise)
                    print("Total activation", activation)
                    print("Time to retrieve", extra_time)
        elif chunk_tobe_matched <= chunk and self.dm[chunk][0] != time:
            retrieved = chunk
            extra_time = model_parameters["rule_firing"]

    if not retrieved:
        if model_parameters["subsymbolic"]:
            extra_time = utilities.retrieval_latency(
                model_parameters["retrieval_threshold"],
                model_parameters["latency_factor"],
                model_parameters["latency_exponent"],
            )
        else:
            extra_time = model_parameters["rule_firing"]
    if self._DMBuffer__finst:
        self.recent.append(retrieved)
        if self._DMBuffer__finst < len(self.recent):
            self.recent.popleft()
    return retrieved, extra_time


def apply(remember: Callable[[str, Any, str], None]) -> None:
    global _ORIGINAL_SETITEM, _ORIGINAL_DELITEM
    remember("DM.__setitem__", declarative.DM, "__setitem__")
    remember("DM.__delitem__", declarative.DM, "__delitem__")
    remember("DMBuffer.retrieve", declarative.DMBuffer, "retrieve")
    if _ORIGINAL_SETITEM is None:
        _ORIGINAL_SETITEM = declarative.DM.__setitem__
    if _ORIGINAL_DELITEM is None:
        _ORIGINAL_DELITEM = declarative.DM.__delitem__
    declarative.DM.__setitem__ = indexed_setitem
    declarative.DM.__delitem__ = indexed_delitem
    declarative.DMBuffer.retrieve = indexed_retrieve


def clear_caches() -> None:
    return None
