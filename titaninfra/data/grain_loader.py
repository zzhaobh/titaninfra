"""Dense DP adapter with optional CPU CP delivery. Only commit publishes a prepared update."""

import json
import math
from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
from itertools import islice

import torch
import torch.distributed as dist
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from titaninfra.config import StreamConfig
from titaninfra.data.budget import DEFAULT_DEVICE_MEMORY_BUDGET, TOKEN_BYTES, patch_bytes
from titaninfra.data.cpu_affinity import affinity, partition
from titaninfra.data.elastic_plan import Counts, StepPlan, place_rows
from titaninfra.data.grain_documents import Occurrence, image_family
from titaninfra.data.grain_packing import digest, next_row, row_seal, tensor_id
from titaninfra.data.grain_plan import Planner, bind_target
from titaninfra.data.grain_workers import Group, RemoteStream, Workers, streams
from titaninfra.data.multimodal.mm_collate import MMCollator
from titaninfra.data.token_collators import _CheckedCollator, _FlatTokenCollator

_trainer_cp = ContextVar("grain_trainer_cp", default=None)


@dataclass(frozen=True)
class Update:
    step: int
    gas: int
    global_input_tokens: int
    global_loss_tokens: int
    global_trajectories: int
    per_stream: dict[str, Counts]
    rank_inputs: tuple[int, ...]
    rank_losses: tuple[int, ...]
    physical_slots: int
    in_row_padding: int
    dummy_slots: int
    plan_digest: str
    realized_digest: str
    row_hashes: tuple[str, ...]


def _evaluation(streams, size, repeat, window):
    epoch = row = 0
    while True:
        before = row
        for a in streams:
            pos = [0, 0]
            cache = {}

            def get(i, a=a, cache=cache, epoch=epoch):
                while i < len(a.source):
                    if i not in cache:
                        req = tuple(
                            Occurrence(a.source.digest, a.sid, epoch, j, j)
                            for j in range(i, min(len(a.source), i + window))
                        )
                        cache.update((d.occurrence.ordinal, d) for d in a.probe(req, size))
                    d = cache[i]
                    if a.fatal(d):
                        raise ValueError("oversized validation trajectory")
                    if not d.reason:
                        return d, i
                    del cache[i]
                    i += 1
                return None

            while (ref := next_row(a, size, row, pos, get)) is not None:
                yield ref
                row += 1
                for i in list(cache):
                    if i < pos[0]:
                        del cache[i]
        if before == row:
            raise ValueError("empty validation pass")
        if not repeat:
            return
        epoch += 1


def _batch_id(batch):
    def identity(x):
        if isinstance(x, dict):
            return {k: identity(v) for k, v in x.items()}
        return tensor_id(x) if torch.is_tensor(x) else x

    return digest(
        identity(dict(batch.as_input_dict(), loss=batch.loss_token_counts, routing=batch.routing_token_counts))
    )


class GrainLoader(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        streams: list[StreamConfig]
        processors: list[Callable]
        asset_files: list[tuple[str, ...]]
        label_vocab_size: int
        global_batch_size: int = -1
        pinned: tuple[str, ...] = ()
        pinned_logical: tuple[str | None, ...] = ()
        metadata_dir: str | None = None
        saved_target: int | None = None
        steps: int | None = None
        mode: str = "strict"
        budget_policy: str = "exact"
        seed: int = 0
        calibration: int = 0
        shuffle: bool = True
        window: int = 16
        lookahead: int = 1024
        num_workers: int = 0
        prefetch: int = 2
        multimodal_worker_cpu_ratio: float = 1.0
        worker_cpu_cores: int | None = None
        block_metrics: object | None = None
        pad_id: int = 0
        validation: bool = False
        repeat: bool = False
        pp: int = 1
        moe: bool = False
        moe_world_size: int = 2
        causal_rows: bool = False
        prefix: "GrainLoader.Config | None" = None

        def build(self, **kwargs):
            if self.prefix is None:
                return BaseDataLoader.Config.build(self, **kwargs)
            from contextlib import ExitStack
            from dataclasses import replace

            from titaninfra.checkpointing.grain import GrainPhases

            with ExitStack() as stack:
                calibration = self.prefix.build(**kwargs)
                stack.callback(calibration.close)
                main = replace(self, prefix=None).build(**kwargs)
                stack.callback(main.close)
                phases = GrainPhases(calibration, main)
                stack.pop_all()
                return phases

        weighted: bool = False
        # The pipe budget of one window: how many raw bytes it may read and
        # how many decoded pixels it may hold. Zero derives the budget from
        # the data (32 GiB and 1 Gi pixels for a multimodal stream, 1 GiB
        # and 64 Mi pixels for a text-only one).
        max_bytes: int = 0
        max_pixels: int = 0
        # The device budget of one rank's local batches for a step. It bounds
        # what reaches GPU memory and is independent of the pipe budget, so
        # raising the pipe budget cannot take the OOM guard with it.
        device_memory_budget: int = DEFAULT_DEVICE_MEMORY_BUDGET
        spatial_merge_size: int = 2

        def for_validation(self, steps):
            from dataclasses import replace

            if type(steps) is not int or steps == 0 or steps < -1:
                raise ValueError("invalid validation steps")
            return replace(
                self, validation=True, budget_policy="exact", steps=None if steps == -1 else steps, repeat=steps != -1
            )

    def __init__(
        self,
        config,
        *,
        dp_world_size,
        dp_rank,
        tokenizer,
        max_context_length,
        num_tokens_per_microbatch,
        vision_processor=None,
        build_mrope_positions: bool | None = None,
        dp_ranks=None,
        cp_group=None,
        auto_close_validation: bool = True,
    ):
        self.cfg = config
        self._auto_close_validation = auto_close_validation
        self.group = g = Group()
        self.size = max_context_length
        self.closed = False
        self.pending = None
        self.index = 0
        self.info = None
        self._bytes = b""

        self.poison = False
        self.drawn = 0
        self.batches = []

        self.generation = 0
        try:
            self._setup(
                config,
                dp_world_size,
                dp_rank,
                tokenizer,
                max_context_length,
                num_tokens_per_microbatch,
                vision_processor,
                dp_ranks,
                cp_group,
                build_mrope_positions=build_mrope_positions,
            )
        except BaseException:
            g.close()
            raise

    def _setup(
        self,
        c,
        dp_world_size,
        dp_rank,
        tokenizer,
        s,
        num_tokens_per_microbatch,
        vision_processor,
        dp_ranks,
        cp_group,
        build_mrope_positions: bool | None = None,
    ):
        g = self.group
        # Establish a common control channel before consulting rank-local topology.
        if g.size > 1:
            world = dist.group.WORLD
            g.control = g.host_group(range(g.size)) if g._needs_host(world) else world
            g.host_only = True
        domains = g.collect(affinity)
        g.agree(lambda: (dp_world_size, cp_group is not None))
        if cp_group is None and dp_world_size != g.size:
            from torchtitan.distributed.context_parallel import spmd_mesh_group

            cp_group = _trainer_cp.get()
            if cp_group is None:
                cp_group = spmd_mesh_group("cp")
        self.cp_group = cp_group
        self.dp_rank = dp_rank
        self.causal_rows = c.causal_rows
        self.dp_size = dp_world_size
        self.producers = list(range(g.size))
        if g.agree(lambda: cp_group is not None):

            def membership():
                dedicated = g._needs_host(cp_group)
                if c.validation:
                    raise ValueError("CP delivery requires Gloo training")
                if dp_ranks is None and dp_world_size != 1:
                    raise ValueError("CP delivery requires dp_ranks for multi-rank DP")
                peers = (g.rank,) if dp_ranks is None else tuple(dp_ranks)
                return dp_rank, peers, tuple(dist.get_process_group_ranks(cp_group)), cp_group.group_name, dedicated

            mesh = g.collect(membership)
            leaders = mesh[0][1]
            width = len(mesh[0][2])
            if width < 2 or width * len(leaders) != g.size:
                raise ValueError("invalid DP x CP dimensions")
            columns = [mesh[r][2] for r in leaders]
            if sorted(r for col in columns for r in col) != list(range(g.size)):
                raise ValueError("invalid CP partition")
            for peers in zip(*columns, strict=True):
                for i, rank in enumerate(peers):
                    if mesh[rank][:3] != (i, peers, columns[i]):
                        raise ValueError("inconsistent DP x CP mesh")
            # Distinct communicators can have identical membership but cannot share a broadcast.
            for col in columns:
                if len({mesh[r][3] for r in col}) != 1:
                    raise ValueError("inconsistent CP group identity")
            self.producers = [col[0] for col in columns]
            self.delivery = cp_group
            # All world ranks create subgroups in the same validated column order.
            for col in columns:
                if any(mesh[r][4] for r in col):
                    channel = g.host_group(col)
                    if g.rank in col:
                        self.delivery = channel

        def preflight():
            host = domains[g.rank][0]
            local = [i for i, v in enumerate(domains) if v[0] == host]
            self.cpus = partition(
                [domains[i][1] for i in local],
                local.index(g.rank),
                cores_per_rank=c.worker_cpu_cores,
            )
            dims = (
                dp_world_size,
                dp_rank,
                s,
                num_tokens_per_microbatch,
                c.pp,
                c.global_batch_size,
                c.num_workers,
                c.prefetch,
                c.max_bytes,
                c.max_pixels,
                c.window,
                c.lookahead,
                c.pad_id,
                c.label_vocab_size,
                c.num_mtp_layers,
                c.calibration,
                c.spatial_merge_size,
                c.device_memory_budget,
            )
            if (
                any(type(x) is not int for x in dims)
                or (c.steps is not None and type(c.steps) is not int)
                or (dp_ranks is not None and any(type(x) is not int for x in dp_ranks))
            ):
                raise ValueError("require integer dimensions")
            if (
                # A zero pipe budget means "derive it from the data", so only
                # a negative value is invalid there.
                c.max_bytes < 0
                or c.max_pixels < 0
                or min(c.window, c.lookahead) < 1
                or c.window > 1024
                or c.spatial_merge_size not in (1, 2)
                or c.device_memory_budget < 1
            ):
                raise ValueError("invalid limits")
            if (
                dp_world_size != len(self.producers)
                or cp_group is None
                and dp_rank != g.rank
                or cp_group is None
                and dp_ranks is not None
                and list(dp_ranks) != list(range(g.size))
                or c.pp != 1
                or c.num_mtp_layers
                or c.max_num_documents is not None
                or s <= 0
                or num_tokens_per_microbatch <= 0
                or num_tokens_per_microbatch % s
            ):
                raise ValueError("require dense world DP, PP=1 and whole rows")
            if (
                type(c.multimodal_worker_cpu_ratio) not in (int, float)
                or not math.isfinite(c.multimodal_worker_cpu_ratio)
                or c.multimodal_worker_cpu_ratio <= 0
            ):
                raise ValueError("invalid multimodal worker cpu ratio")
            if c.worker_cpu_cores is not None and (
                type(c.worker_cpu_cores) is not int or c.worker_cpu_cores < 1
            ):
                raise ValueError("invalid worker limits or padding")
            if c.worker_cpu_cores is not None and c.num_workers > c.worker_cpu_cores:
                raise ValueError("num_workers exceeds worker_cpu_cores")
            if c.num_workers > min(64, len(self.cpus)):
                raise ValueError("num_workers exceeds rank CPU domain")
            if (
                not 0 <= c.num_workers <= min(64, len(self.cpus))
                or not 1 <= c.prefetch <= 64
                or not 0 <= c.pad_id < c.label_vocab_size
            ):
                raise ValueError("invalid worker limits or padding")
            if c.validation and (c.steps is not None and c.steps < 1 or c.repeat != (c.steps is not None)):
                raise ValueError("repeat requires positive validation bound")
            if c.budget_policy not in ("exact", "cumulative"):
                raise ValueError("unknown budget policy")
            target = bind_target(
                s,
                c.global_batch_size,
                dp=self.dp_size,
                local_batch_size=num_tokens_per_microbatch // s,
                saved=c.saved_target,
            )
            fixed_sft = c.mode == "infinite" and c.steps is not None and c.steps > 0
            moe_sft = (
                c.budget_policy == "cumulative"
                and (fixed_sft or (c.steps is None and c.mode == "strict"))
                and not c.calibration
                and not c.validation
                and not c.repeat
                and bool(c.streams)
                and all(
                    stream.data_type == "messages"
                    and stream.pack_strategy.value == "full_sample"
                    and stream.resolution_policy is None
                    and (
                        (stream.proportion == 1.0 and stream.choose is None and stream.repeat is None)
                        if fixed_sft
                        else (stream.choose or stream.repeat)
                    )
                    for stream in c.streams
                )
            )
            if (
                c.moe
                and not moe_sft
                and (
                    cp_group is not None
                    or c.moe_world_size not in (2, 8)
                    or self.dp_size != c.moe_world_size
                    or c.mode != "cycle"
                    or c.budget_policy != "exact"
                    or c.validation
                    or c.calibration
                    or c.weighted
                    or target != self.dp_size * num_tokens_per_microbatch
                )
            ):
                raise ValueError("Grain MoE requires full world DP cycle rows")
            return (
                target,
                c.window,
                c.lookahead,
                c.spatial_merge_size,
                s,
                num_tokens_per_microbatch // s,
                c.validation,
                c.steps,
                c.repeat,
                c.pad_id,
                c.label_vocab_size,
                c.weighted,
                c.mode,
                c.seed,
                c.shuffle,
                c.calibration,
                c.global_batch_size,
                c.saved_target,
                c.budget_policy,
                c.moe,
                c.causal_rows,
                c.device_memory_budget,
            )

        agreed = g.agree(preflight)
        self.target, self.m = agreed[0], agreed[5]
        self.budget_policy = c.budget_policy
        self.main_steps = c.steps
        self.workers = None

        def setup():
            self.local = streams(c)
            self.logical = [getattr(a.source, "logical", None) for a in self.local.values()]
            self.legacy = False
            self.remote = [
                RemoteStream(a.config, a.source, a.tokenizer, a.assets, a.mix_weight, g) for a in self.local.values()
            ]
            self.mm = any(a.config.resolution_policy for a in self.local.values())
            self.weighted = c.weighted or any(a.config.data_type == "messages" for a in self.local.values())
            options = dict(num_tokens_per_microbatch=num_tokens_per_microbatch, max_context_length=s, pad_id=c.pad_id)
            mrope_options = {} if build_mrope_positions is None else {"build_mrope_positions": build_mrope_positions}

            def make():
                return (
                    MMCollator(tokenizer, spatial_merge_size=c.spatial_merge_size, **mrope_options, **options)
                    if self.mm
                    else _FlatTokenCollator(**options)
                )

            collator = make()
            self.reference = make()
            self.visual = (
                getattr(collator, "_special_token_ids", None),
                c.spatial_merge_size,
                getattr(collator, "build_mrope_positions", False),
            )
            if self.mm and (
                c.spatial_merge_size
                != (2 if collator.build_mrope_positions or "media_start_id" in self.visual[0] else 1)
                or getattr(getattr(vision_processor, "config", None), "spatial_merge_size", c.spatial_merge_size)
                != c.spatial_merge_size
            ):
                raise ValueError("unsupported merge size")
            self.collate = _CheckedCollator(collator, c.label_vocab_size)
            # All ranks serve distributed probes; only producers need materialization pools.
            worker_cfg = c if g.rank in self.producers else replace(c, num_workers=0)
            self.workers = g.workers = Workers(self.local, worker_cfg, self.cpus)
            return self.logical, [a.identity for a in self.remote], getattr(collator, "_special_token_ids", None)

        try:
            g.agree(setup)
            if c.validation:
                self.eval_rows = _evaluation(self.remote, s, c.repeat, c.window)
            else:
                self._reset(None)
        except Exception:
            self.close()
            raise

    def _encode(self, p):
        data = dict(
            version=3,
            occurrences=p.occurrences,
            visual=self.visual,
            terminal=p.terminal_audit,
            planner=p.snapshot(),
            steps=p.main_steps,
            size=self.size,
            mode=p.mode,
            streams=[a.identity for a in self.remote],
            pad=self.cfg.pad_id,
            weighted=self.weighted,
            vocab=self.cfg.label_vocab_size,
            exclusions={k: dict(Counter(d.reason for d in v)) for k, v in p.exclusions.items()},
        )
        if p.budget_policy != "exact":
            data["budget_policy"] = p.budget_policy
            if p.auto:
                data["finite_budget"] = (p.final_summary["totals"]["trained"][0], p.longest_row)
        if any(self.logical) and not self.legacy:
            data["logical"] = self.logical
        return json.dumps(dict(data, checksum=digest(data)), sort_keys=True, separators=(",", ":")).encode()

    def _reset(self, raw):
        c = self.cfg

        def create():
            snapshot = None
            if raw is not None:
                data = json.loads(raw)
                snapshot = data["planner"]
                self.legacy = "logical" not in data and any(self.logical)
                if self.legacy and any(hasattr(a.source, "records") for a in self.local.values()):
                    raise ValueError("legacy checkpoint requires original source")
                if not self.legacy and data.get("logical", self.logical) != self.logical:
                    raise ValueError("logical source identity drift")
            target = self.target
            if snapshot is not None:
                target = bind_target(
                    self.size,
                    c.global_batch_size,
                    dp=self.dp_size,
                    local_batch_size=self.m,
                    saved=snapshot["target"],
                )
                if c.saved_target is not None and target != c.saved_target:
                    raise ValueError("saved target conflict")
            p = Planner(
                self.remote,
                seq_len=self.size,
                target=target,
                steps=c.steps,
                mode=c.mode,
                budget_policy=self.budget_policy,
                calibration=c.calibration,
                seed=c.seed,
                shuffle=c.shuffle,
                window=c.window,
                lookahead=c.lookahead,
                snapshot=snapshot,
                causal_rows=self.causal_rows,
                metadata_dir=c.metadata_dir,
            )
            p.advance(restoring=True)
            blob = self._encode(p)
            if raw is not None and raw != blob:
                raise ValueError("checkpoint identity drift")
            self.planner = p
            return blob, p.main_steps, p.kernel.cursor.step, target, p.auto

        self._bytes, self.main_steps, self.index, self.target, self.auto = self.group.leader(create)
        self.generation += 1
        self.pending = self.info = None
        self.poison = False
        self.drawn = 0
        self.batches = []

    @property
    def terminal_audit(self):
        return json.loads(self._bytes)["terminal"] if self._bytes else None

    @property
    def worker_stats(self):
        """Return a snapshot of worker task timings, in-flight peaks and budget counters."""
        return self.workers.stats() if self.workers is not None else {}

    def _transition(self, action, generation=None):
        def check():
            if self.closed:
                raise ValueError("closed")
            if action == "restore":
                return digest((action, [s.identity for s in self.remote], self.visual))
            if generation is not None and generation != self.generation:
                raise ValueError("stale iterator")
            if self.poison:
                raise ValueError("publication failed; restore required")
            if self.info and (len(self.batches) != self.info.gas or self.pending.digest != self.info.plan_digest):
                raise ValueError("pending drift")
            if (
                action == "draw"
                and self.info
                and self.drawn < self.info.gas
                and _batch_id(self.batches[self.drawn]) != self.seals[self.drawn]
            ):
                raise ValueError("prepared batch drift")
            return digest(
                (
                    action,
                    self.index,
                    self.drawn,
                    self.target,
                    self.poison,
                    sha256(self._bytes).hexdigest(),
                    asdict(self.info) if self.info else None,
                    asdict(self.pending) if self.pending else None,
                )
            )

        self.group.agree(check)

    def state_dict(self):
        return {"data_plan": self._bytes}

    def load_state_dict(self, state_dict):
        self._transition("restore")

        def check():
            if (
                self.closed
                or self.cfg.validation
                or set(state_dict) != {"data_plan"}
                or type(state_dict["data_plan"]) is not bytes
            ):
                raise ValueError("missing data_plan")
            raw = state_dict["data_plan"]
            data = json.loads(raw)
            if not isinstance(data, dict) or data.pop("checksum", None) != digest(data):
                raise ValueError("corrupt data_plan")
            if data.get("budget_policy", "exact") != self.budget_policy:
                raise ValueError("budget policy mismatch")
            return sha256(raw).hexdigest()

        self.group.agree(check)
        self._reset(state_dict["data_plan"])

    def _plan(self):
        if self.cfg.validation:
            refs = tuple(islice(self.eval_rows, self.m * self.group.size))
            if not refs:
                return None
            plan = StepPlan(self.index, tuple(r.row for r in refs))
        else:
            plan = self.planner.advance()
            if plan is None:
                return None
            refs = self.planner.refs
        return plan, refs, place_rows(plan, dp=self.dp_size, local_batch_size=self.m)

    def _dummy(self):
        x = torch.full((self.size,), self.cfg.pad_id, dtype=torch.long)
        return dict(
            input=x, positions=torch.full_like(x, -1), padding_mask=torch.ones_like(x, dtype=torch.bool)
        ), torch.full_like(x, -100)

    def _local(self, plan, refs, grid):
        waves = grid[self.dp_rank]
        # `waves` are this rank's microbatches (gas). Each wave holds `self.m`
        # rows of `self.size` token slots, so the product is exactly the
        # token count stored across `self.batches`, not a per-microbatch
        # count (`self.m` is rows per microbatch).
        tokens = len(waves) * self.size * self.m
        # The device guard measures the real occupancy of the local step
        # and compares it against its own budget. It must not read the pipe
        # budget: that budget is a fuse for a pathological row, and scaling
        # it would scale the OOM protection with it.
        occupied_patches = sum(
            patch_bytes(
                plan.rows[i].visual_patches,
                image_family(self.local[plan.rows[i].stream_id].config),
            )
            for wave in waves
            for i in wave
            if i is not None
        )
        occupancy = occupied_patches + tokens * TOKEN_BYTES
        if occupancy > self.cfg.device_memory_budget:
            raise ValueError("prepared window budget")
        self.seals = []
        blocks = self.cfg.block_metrics is not None and self.cfg.block_metrics.enabled
        jobs = (
            (refs[i].row.stream_id, refs[i], self.size, self.cfg.pad_id, blocks)
            for wave in waves
            for i in wave
            if i is not None
        )
        results = self.workers.ordered(jobs)
        self.batches = []
        records = []
        for wave in waves:
            rows = []
            codes = []
            for i in wave:
                if i is None:
                    rows.append(self._dummy())
                    if blocks:
                        codes.append(torch.zeros(self.size, dtype=torch.uint8))
                    continue
                output, labels, seal = next(results)
                if blocks:
                    codes.append(output.pop("block_type_ids"))
                if row_seal(refs[i], output, labels) != seal:
                    raise ValueError("worker drift")
                rows.append((output, labels))
            for o, y in rows:
                if self.weighted:
                    o.setdefault("loss_weights", y.ne(-100).float())
                if ("loss_weights" in o) != self.weighted:
                    raise ValueError("unexpected weights")
            rope = None
            if self.visual[2] and any("pixel_values" in o for o, _ in rows):
                from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator

                from titaninfra.data.multimodal.mm_collate import _MRopeStub

                ids, merge, _ = self.visual
                rope = tensor_id(
                    torch.cat(
                        [
                            MultiModalCollator._build_mrope_positions(
                                _MRopeStub(merge),
                                o["input"],
                                torch.as_tensor(o.get("grid_thw", []), dtype=torch.long).reshape(-1, 3),
                                None,
                                o["positions"],
                                image_token_id=ids["image_id"],
                                video_token_id=ids["video_id"],
                            )
                            for o, _ in rows
                        ]
                    )
                )
            expected_id = _batch_id(self.reference(rows))
            b = self.collate(rows)
            invalid = (b.input < 0) | (b.input >= self.cfg.label_vocab_size)
            if invalid.any():
                index = invalid.nonzero()[0].item()
                raise ValueError(
                    f"input {b.input[index].item()} at token {index} outside [0, {self.cfg.label_vocab_size})"
                )
            if type(b) is not TokenizedTrainingMicrobatch:
                raise ValueError("wrong microbatch type")
            if rope is not None and (
                "mrope_positions" not in b.model_kwargs or tensor_id(b.model_kwargs["mrope_positions"]) != rope
            ):
                raise ValueError("mRoPE drift")
            if _batch_id(b) != expected_id:
                raise ValueError("batch tensor drift")
            self.seals.append(expected_id)
            if int(b.loss_token_counts) != int(b.labels.ne(-100).sum()) or b.routing_token_counts.tolist() != [
                int((~b.padding_mask).sum())
            ]:
                raise ValueError("microbatch counts")
            kw = b.model_kwargs
            patches = images = 0
            for j, (i, (o, y)) in enumerate(zip(wave, rows, strict=True)):
                sl = slice(j * self.size, (j + 1) * self.size)
                mask = b.padding_mask[sl]
                labels = b.labels[sl]
                actual = [b.input[sl], b.positions[sl], mask, labels]
                expected = [o["input"], o["positions"], o["padding_mask"], y]
                if self.weighted:
                    w = kw["loss_kwargs"]["loss_weights"][sl]
                    if w[mask].any() or not w.isfinite().all() or (w < 0).any():
                        raise ValueError("bad weights")
                    actual.append(w)
                    expected.append(o["loss_weights"])
                if (
                    any(not torch.equal(x, z) or x.dtype != z.dtype for x, z in zip(actual, expected, strict=True))
                    or labels[mask].ne(-100).any()
                ):
                    raise ValueError("collation drift")
                n = int((~mask).sum())
                loss = int(labels.ne(-100).sum())
                if i is None:
                    if n or loss or "pixel_values" in o:
                        raise ValueError("nonempty dummy")
                    continue
                r = plan.rows[i]
                if (n, loss) != (r.input_tokens, r.loss_tokens) or not torch.equal(mask, torch.arange(self.size) >= n):
                    raise ValueError("row count drift")
                if "pixel_values" in o:
                    end = patches + r.visual_patches
                    stop = images + len(o["grid_thw"])
                    pv = kw["pixel_values"][patches:end]
                    grid_tensor = kw["grid_thw"][images:stop]
                    if not torch.equal(pv, o["pixel_values"]) or not torch.equal(
                        grid_tensor, torch.tensor(o["grid_thw"])
                    ):
                        raise ValueError("visual drift")
                    actual.extend([pv, grid_tensor])
                    patches, images = end, stop
                    if "mrope_positions" in kw:
                        actual.append(kw["mrope_positions"][sl])
                records.append((i, n, loss, digest([tensor_id(x) for x in actual])))
            if patches != len(kw.get("pixel_values", ())) or images != len(kw.get("grid_thw", ())):
                raise ValueError("extra images")
            if blocks:
                ids = torch.cat(codes)
                if not self.weighted or not torch.equal(ids.ne(0), b.labels.ne(-100)):
                    raise ValueError("unsupported block metrics labels")
                b.model_kwargs["loss_kwargs"]["block_type_ids"] = ids
                self.seals[-1] = _batch_id(b)
            if self.cfg.moe and (
                int(b.routing_token_counts.sum()) != int((~b.padding_mask).sum())
                or int(b.loss_token_counts) != int(b.labels.ne(-100).sum())
            ):
                raise ValueError("MoE microbatch accounting drift")
            self.batches.append(b)
        return len(self.batches), records

    def _cp_payload(self):
        from torch.utils._pytree import tree_flatten

        # Validate and stage views before the world exchanges producer errors.
        descriptors, tensors = [], []
        for batch in self.batches:
            leaves, spec = tree_flatten({f.name: getattr(batch, f.name) for f in fields(batch)})
            metadata = []
            for value in leaves:
                if isinstance(value, torch.Tensor):
                    if value.device.type != "cpu" or value.layout != torch.strided or value.is_quantized:
                        raise ValueError("expected dense CPU batch tensor")
                    tensors.append(value.detach().contiguous())
                    metadata.append((tuple(value.shape), value.dtype))
                elif type(value) in (int, float, str, bool, type(None)):
                    metadata.append(value)
                else:
                    raise ValueError("unsupported CP batch metadata")
            descriptors.append((spec, metadata))
        return (descriptors, self.seals), tensors

    def _deliver(self, owner, payload):
        from torch.utils._pytree import tree_unflatten

        header, tensors = payload if payload is not None else (None, ())
        packet = [header]
        dist.broadcast_object_list(packet, src=owner, group=self.delivery, device=torch.device("cpu"))
        descriptors, self.seals = packet[0]
        source = iter(tensors)
        if payload is None:
            self.batches = []
        for spec, metadata in descriptors:
            leaves = []
            for value in metadata:
                if isinstance(value, tuple):
                    shape, dtype = value
                    value = next(source) if payload is not None else torch.empty(shape, dtype=dtype, device="cpu")
                    if value.numel():
                        dist.broadcast(value, src=owner, group=self.delivery)
                leaves.append(value)
            if payload is None:
                self.batches.append(TokenizedTrainingMicrobatch(**tree_unflatten(leaves, spec)))

    def prepare_step(self, *, reserve_batch: Callable[[int], None] | None = None):
        g = self.group
        self._transition("prepare")
        if self.closed:
            raise ValueError("closed")
        if self.info:
            return self.info
        item = g.leader(self._plan)
        if item is None:
            return None
        plan, refs, grid = item
        owner = self.producers[self.dp_rank]
        payload = None

        def prepare_local():
            nonlocal payload
            if g.rank != owner:
                return None
            if reserve_batch is not None:
                reserve_batch(len(grid[self.dp_rank]))
            report = self._local(plan, refs, grid)
            if self.cp_group is not None:
                payload = self._cp_payload()
            return report

        reports = g.collect(prepare_local)
        results = [reports[r] for r in self.producers]
        if self.cp_group is not None:
            self._deliver(owner, payload)
        gas = len(grid[0])
        records = sorted(r for _, rows in results for r in rows)
        inputs = tuple(sum(r[1] for r in rows) for _, rows in results)
        losses = tuple(sum(r[2] for r in rows) for _, rows in results)
        if (
            (
                self.cfg.moe
                and self.budget_policy == "exact"
                and (gas != 1 or any(n != self.m * self.size for n in inputs) or inputs != losses)
            )
            or plan.step != self.index
            or any(length != gas for length, _ in results)
            or [r[0] for r in records] != list(range(len(refs)))
            or sum(inputs) != plan.global_input_tokens
            or sum(losses) != plan.global_loss_tokens
            or not sum(losses)
            or not self.cfg.validation
            and self.budget_policy == "exact"
            and sum(inputs) != self.target
        ):
            raise ValueError("global accounting mismatch")
        ledger = {k: Counts(0, 0, 0) for k in self.local}
        for r in plan.rows:
            x, y, z = ledger[r.stream_id]
            ledger[r.stream_id] = Counts(x + r.input_tokens, y + r.loss_tokens, z + r.trajectories)
        hashes = tuple(r[3] for r in records)
        slots = gas * self.dp_size * self.m * self.size
        self.pending = plan
        self.drawn = 0
        self.info = Update(
            plan.step,
            gas,
            sum(inputs),
            sum(losses),
            plan.global_trajectories,
            ledger,
            inputs,
            losses,
            slots,
            len(refs) * self.size - sum(inputs),
            slots - len(refs) * self.size,
            plan.digest,
            digest(hashes),
            hashes,
        )
        self._prepared = digest((asdict(plan), asdict(self.info)))
        return self.info

    def commit(self, step):
        self._transition("commit")

        def check():
            if (
                self.closed
                or self.cfg.validation
                or self.info is None
                or type(step) is not int
                or step != self.index
                or self.drawn != self.info.gas
                or (self.budget_policy == "exact" and self.info.global_input_tokens != self.target)
                or digest((asdict(self.pending), asdict(self.info))) != self._prepared
                or sum(int((~b.padding_mask).sum()) for b in self.batches) != self.info.rank_inputs[self.dp_rank]
                or sum(int(b.labels.ne(-100).sum()) for b in self.batches) != self.info.rank_losses[self.dp_rank]
            ):
                raise ValueError("invalid commit")
            return step, self.info.plan_digest, self.info.realized_digest

        self.group.agree(check)

        def publish():
            self.planner.ack(self.pending)
            return self._encode(self.planner)

        self.poison = True
        self._bytes = self.group.leader(publish)
        self.poison = False
        self.drawn = 0
        self.index += 1
        self.info = self.pending = None
        self.batches = []

    def __iter__(self):
        return self._iterate(self.generation)

    def _iterate(self, generation):
        try:
            while True:
                self._transition("draw", generation)
                if self.cfg.validation and self.cfg.steps is not None and self.index >= self.cfg.steps:
                    return
                if self.info is None and self.prepare_step() is None:
                    return
                if self.drawn >= self.info.gas:
                    raise ValueError("commit required")
                self.drawn += 1
                batch = self.batches[self.drawn - 1]
                if self.causal_rows:
                    # Keep the sealed packed row intact; Flex infers document boundaries from position resets.
                    batch = replace(batch, positions=torch.arange(self.size, dtype=batch.positions.dtype))
                yield batch
                if self.cfg.validation:
                    self.index += 1
                    self.drawn = 0
                    self.info = self.pending = None
        finally:
            if self.cfg.validation and self._auto_close_validation:
                self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                if self.workers:
                    self.workers.close()
            finally:
                self.batches = []
                self.group.close()
