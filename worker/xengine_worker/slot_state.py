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


class HostSlotSnapshotPool:
    """Host DRAM snapshot arena backing zero-recompute slot-state retraction/restore.

    Each snapshot slot stores one packed `SlotStateLayout` byte row plus its bound
    `admission_id` and SHA-256 checksum so corrupt or mismatched restores fail closed
    with typed `KV_TRANSFER_STATUS_*` codes without modifying live device slots.
    """

    def __init__(self, layout: SlotStateLayout, num_snapshot_slots: int) -> None:
        if num_snapshot_slots <= 0:
            raise ValueError(f"num_snapshot_slots must be > 0 (got {num_snapshot_slots})")
        self.layout = layout
        self.num_snapshot_slots = int(num_snapshot_slots)
        self._arena = torch.zeros(
            (self.num_snapshot_slots, layout.row_bytes), dtype=torch.uint8, device="cpu"
        )
        self._admissions: list[int] = [0] * self.num_snapshot_slots
        self._checksums: list[bytes | None] = [None] * self.num_snapshot_slots

    def snapshot_slot(self, phys_slot: int, dram_slot: int, admission_id: int) -> int:
        """Pack `phys_slot` from device owners into host `dram_slot` and record checksum."""
        from xengine_worker.shm_bridge import (
            KV_TRANSFER_STATUS_IO_ERROR,
            KV_TRANSFER_STATUS_OK,
            KV_TRANSFER_STATUS_SLOT_MISMATCH,
        )

        if dram_slot < 0 or dram_slot >= self.num_snapshot_slots or admission_id <= 0:
            return KV_TRANSFER_STATUS_SLOT_MISMATCH
        device = self.layout.fields[0].tensor.device
        slots_t = torch.tensor([int(phys_slot)], dtype=torch.int64, device=device)
        adm_t = torch.tensor([int(admission_id)], dtype=torch.int64, device=device)
        try:
            packed = pack_slot_rows(self.layout, slots_t, adm_t)
        except ValueError:
            return KV_TRANSFER_STATUS_SLOT_MISMATCH
        except RuntimeError:
            return KV_TRANSFER_STATUS_IO_ERROR
        host_row = packed.to(device="cpu", copy=True)[0]
        self._arena[dram_slot].copy_(host_row)
        self._admissions[dram_slot] = int(admission_id)
        self._checksums[dram_slot] = hashlib.sha256(bytes(host_row.tolist())).digest()
        return KV_TRANSFER_STATUS_OK

    def restore_slot(self, phys_slot: int, dram_slot: int, admission_id: int) -> int:
        """Verify checksum & admission, then unpack host `dram_slot` into live `phys_slot`."""
        from xengine_worker.shm_bridge import (
            KV_TRANSFER_STATUS_CHECKSUM_MISMATCH,
            KV_TRANSFER_STATUS_IO_ERROR,
            KV_TRANSFER_STATUS_OK,
            KV_TRANSFER_STATUS_SLOT_MISMATCH,
        )

        if dram_slot < 0 or dram_slot >= self.num_snapshot_slots or admission_id <= 0:
            return KV_TRANSFER_STATUS_SLOT_MISMATCH
        expected_digest = self._checksums[dram_slot]
        if expected_digest is None or self._admissions[dram_slot] != int(admission_id):
            return KV_TRANSFER_STATUS_SLOT_MISMATCH
        host_row = self._arena[dram_slot]
        actual_digest = hashlib.sha256(bytes(host_row.tolist())).digest()
        if actual_digest != expected_digest:
            return KV_TRANSFER_STATUS_CHECKSUM_MISMATCH

        device = self.layout.fields[0].tensor.device
        dev_rows = host_row.unsqueeze(0).to(device=device, copy=True)
        slots_t = torch.tensor([int(phys_slot)], dtype=torch.int64, device=device)
        adm_t = torch.tensor([int(admission_id)], dtype=torch.int64, device=device)
        try:
            unpack_slot_rows(self.layout, dev_rows, slots_t, adm_t)
        except ValueError:
            return KV_TRANSFER_STATUS_SLOT_MISMATCH
        except RuntimeError:
            return KV_TRANSFER_STATUS_IO_ERROR
        self.discard_slot(dram_slot)
        return KV_TRANSFER_STATUS_OK

    def discard_slot(self, dram_slot: int) -> None:
        if 0 <= dram_slot < self.num_snapshot_slots:
            self._admissions[dram_slot] = 0
            self._checksums[dram_slot] = None

