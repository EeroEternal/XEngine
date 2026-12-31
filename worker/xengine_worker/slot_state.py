# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Aligned, admission-bound rows for cold slot transfers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from typing import Protocol

import torch

SLOT_STATE_ALIGNMENT = 16
PREPARED_MARKER_BYTES = 16


class SlotStateExporter(Protocol):
    def slot_state_tensors(self) -> Mapping[str, torch.Tensor]:
        """Return named live tensors, with slot dimension first."""
        ...


def audit_slot_state_owner(
    owner: SlotStateExporter, capacity: int, *, scratch: tuple[str, ...] = ()
) -> None:
    declared = owner.slot_state_tensors()
    for name, value in vars(owner).items():
        if not isinstance(value, torch.Tensor) or not value.ndim or value.shape[0] != capacity:
            continue
        if name not in scratch and declared.get(name) is not value:
            raise ValueError(
                f"[XEngine-SLOT-01] unclassified slot tensor {name} "
                "| incomplete restore leaks state across requests "
                "| Fix: export the live row or explicitly classify scratch"
            )


@dataclass(frozen=True)
class _Field:
    tensor: torch.Tensor
    offset: int
    width: int
    admission: bool


class SlotStateLayout:
    def __init__(self, owners: Mapping[str, SlotStateExporter]) -> None:
        self.fields: list[_Field] = []
        offset = PREPARED_MARKER_BYTES
        schema = []
        for owner, exporter in sorted(owners.items()):
            for name, tensor in sorted(exporter.slot_state_tensors().items()):
                if not tensor.ndim or not tensor.numel():
                    raise ValueError("slot state requires nonempty rows")
                if self.fields:
                    ref = self.fields[0].tensor
                    if tensor.device != ref.device or tensor.shape[0] != ref.shape[0]:
                        raise ValueError("slot state owners must share capacity and device")
                width = tensor[0].numel() * tensor.element_size()
                schema.append((owner, name, str(tensor.dtype), tuple(tensor.shape[1:]), offset))
                admission = name == "slot_admission_ids"
                if admission and (tensor.ndim != 1 or tensor.dtype != torch.int64):
                    raise ValueError("expected int64 admission vector")
                self.fields.append(_Field(tensor, offset, width, admission))
                offset += -(-width // SLOT_STATE_ALIGNMENT) * SLOT_STATE_ALIGNMENT
        if not self.fields:
            raise ValueError("empty slot layout")
        self.row_bytes = offset
        self.schema_id = int.from_bytes(hashlib.sha256(repr(schema).encode()).digest()[:8], "little", signed=True)

    def marker(self, slots: torch.Tensor, admissions: torch.Tensor) -> torch.Tensor:
        ref = self.fields[0].tensor
        if (
            slots.dtype != torch.int64 or admissions.dtype != torch.int64
            or slots.ndim != 1 or admissions.shape != slots.shape
            or slots.device != ref.device or admissions.device != ref.device
        ):
            raise ValueError("expected matching int64 slot and admission vectors on owner device")
        if (
            slots.unique().numel() != slots.numel()
            or not bool(((slots >= 0) & (slots < ref.shape[0]) & (admissions > 0)).all())
        ):
            raise ValueError("invalid or duplicate slot or unprepared admission")
        return torch.stack((torch.full_like(admissions, self.schema_id), admissions), dim=1).view(torch.uint8)


def pack_slot_rows(
    layout: SlotStateLayout, slots: torch.Tensor, admissions: torch.Tensor
) -> torch.Tensor:
    marker = layout.marker(slots, admissions)
    rows = torch.zeros((len(slots), layout.row_bytes), device=slots.device, dtype=torch.uint8)
    for field in layout.fields:
        selected = field.tensor.index_select(0, slots)
        if field.admission and not torch.equal(selected, admissions):
            raise ValueError("source slot admission mismatch")
        data = selected.contiguous().view(torch.uint8)
        rows[:, field.offset : field.offset + field.width].copy_(data.reshape(len(slots), field.width))
    rows[:, :PREPARED_MARKER_BYTES].copy_(marker)
    return rows


def unpack_slot_rows(
    layout: SlotStateLayout, rows: torch.Tensor, slots: torch.Tensor, admissions: torch.Tensor
) -> None:
    marker = layout.marker(slots, admissions)
    if (
        rows.dtype != torch.uint8 or rows.device != slots.device
        or rows.shape != (len(slots), layout.row_bytes)
        or not torch.equal(rows[:, :PREPARED_MARKER_BYTES], marker)
    ):
        raise ValueError("unprepared slot row or schema/admission mismatch")
    for field in layout.fields:
        if field.admission and not torch.equal(
            rows[:, field.offset : field.offset + field.width], marker[:, 8:]
        ):
            raise ValueError("slot payload admission mismatch")
    for field in layout.fields:
        data = rows[:, field.offset : field.offset + field.width].clone(memory_format=torch.contiguous_format)
        field.tensor.index_copy_(
            0, slots, data.view(field.tensor.dtype).reshape(len(slots), *field.tensor.shape[1:])
        )
