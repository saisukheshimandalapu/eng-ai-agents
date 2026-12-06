"""ingest <pdf>: read one paper and add what it says to the lake.

The flow, in order:
  1. register()   the PDF goes into kdb.media (RegisterMedia), so rows can cite it by sha256.
  2. read_pdf()   every page as text, read column by column, with table numbers tagged ⟨id⟩.
  3. extract()    the model reads a few pages at a time and returns typed facts: models, datasets,
                  training links and results. A validator checks every quote against the page and
                  every result against its tagged cell, sends mistakes back, and after a few tries
                  drops what is still wrong instead of writing it.
  4. write_rows() merges the facts into rows, highlights every quote and value in
                  annotated/<arxiv-id>.pdf, registers that copy, and writes the rows with
                  UpsertObjects (dry_run, then submit). Only rows this paper affects change.
  5. check()      okf-validate and okf-ground on the rows just written.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
from kdb_tools import guard
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.base import _ident
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.agent import Chunk, Quote, toolset
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.usage import UsageLimits

from .pages import Cell, PageText, paper_title, read_pdf
from .terms import Terms

PARALLEL = 6  # chunks of one paper read at the same time
LIMITS = UsageLimits(request_limit=150)  # model calls per chunk, tool calls and retries included
CHUNK_TIMEOUT = 240  # seconds one try of one chunk may take
CHUNK_ATTEMPTS = 4  # tries per chunk when the provider fails mid-answer
RETRIES = 3  # how often the model may fix its output before bad items are dropped
PROMPT_RESERVE = 4000  # tokens kept free (within the guard's share) for instructions, schema and retries

# The arXiv version of every library paper, as the project page lists it.
VERSIONS = {
    "2112.03227": "v4", "2212.06817": "v2", "2304.13705": "v1", "2308.12952": "v3", "2303.04137": "v5",
    "2306.03310": "v2", "2310.08864": "v9", "2307.15818": "v1", "2411.19650": "v1", "2403.12945": "v2",
    "2405.12213": "v2", "2406.09246": "v3", "2410.07864": "v2", "2412.14058": "v4", "2405.05941": "v1",
    "2409.12514": "v5", "2412.10345": "v3", "2410.24164": "v4", "2503.22020": "v1", "2503.19757": "v2",
    "2501.09747": "v1", "2503.14734": "v2", "2504.19854": "v1", "2502.19645": "v2", "2505.19789": "v4",
    "2509.09674": "v1", "2506.01844": "v1", "2501.15830": "v5", "2505.06111": "v3", "2504.16054": "v1",
    "2510.13626": "v3",
}

V = "https://kdb.aegean.ai/vla/classes/"
CLASS = {t: V + s for t, s in [("papers", "paper"), ("models", "model"), ("datasets", "dataset"),
                               ("trained_on", "trained-on"), ("results", "result"), ("contested", "contested")]}


# --- what the model returns -------------------------------------------------------------------

class ModelFact(Quote):
    name: str = Field(description="the model's name as the paper writes it, without citation brackets")
    aliases: list[str] = Field(default_factory=list, description="other names the paper uses for the same model")
    description: str = Field(description="one sentence in your own words that the quote supports")
    introduced_here: bool = Field(default=False, description="true if this paper presents this model")
    is_vla: bool = Field(default=False, description="true if it is a vision-language-action model")


class DatasetFact(Quote):
    name: str = Field(description="the dataset's name as the paper writes it")
    aliases: list[str] = Field(default_factory=list)
    description: str = Field(description="one sentence in your own words that the quote supports")
    collection: list[str] = Field(description="how the data was collected: words from the collection list")
    embodiments: list[str] = Field(default_factory=list, description="robots in the data, from the embodiment list")
    tasks: list[str] = Field(default_factory=list, description="tasks in the data, from the task list")


class TrainingFact(Quote):
    model: str = Field(description="the model that was trained")
    dataset: str = Field(description="the dataset it was trained on")
    role: str = Field(description="what the dataset was used for: a word from the role list")
    dataset_collection: list[str] = Field(default_factory=list, description=(
        "when the dataset is not in the kDB yet and not among your datasets: how it was collected, from the "
        "collection list (such as Cross-embodiment pooling for Open X-Embodiment, Teleoperation for BridgeData V2)"))


class ResultFact(BaseModel):
    model: str = Field(description="the model the number belongs to; for 'Ours' use the name of the paper's model")
    page: int = Field(description="the page the table is on")
    cell: int = Field(description="the ⟨id⟩ written after the number in the page text")
    value: str = Field(description="the number exactly as printed, such as 76.5")
    metric: str = Field(description="what the number measures, such as success rate (%)")
    task: str
    benchmark: str
    suite: str = Field(description="the suite of the benchmark; the benchmark itself when it has no suites")
    embodiment: str
    perturbation: str | None = Field(default=None, description="only for results under a perturbation")
    trials: int | None = Field(default=None, description="trials the paper states for this number, else null")
    trials_quote: Quote | None = Field(default=None, description="the sentence that states the trial count")


class ChunkFacts(BaseModel):
    models: list[ModelFact] = Field(default_factory=list)
    datasets: list[DatasetFact] = Field(default_factory=list)
    training: list[TrainingFact] = Field(default_factory=list)
    results: list[ResultFact] = Field(default_factory=list)

    def extend(self, other: "ChunkFacts") -> None:
        for k in ("models", "datasets", "training", "results"):
            getattr(self, k).extend(getattr(other, k))

    def count(self) -> int:
        return len(self.models) + len(self.datasets) + len(self.training) + len(self.results)


INSTRUCTIONS = """\
You read pages of a research paper about vision-language-action (VLA) robot models and return facts as data.

Return four kinds of facts:
- models: every model the pages describe or evaluate, including baselines. Quote the sentence that best
  describes it. Set introduced_here for the model this paper presents.
- datasets: every robot dataset the pages describe, with how it was collected.
- training: each time the pages say a model was trained, pretrained, fine-tuned or co-trained on a dataset.
  Name the dataset as it is generally known (Open X-Embodiment, BridgeData V2, DROID), not a subset or a task.
- results: numbers from result tables. Each number in a table is followed by an id such as 76.5⟨12⟩.
  Give that id as cell and the number as value. Include averages only if the table prints them.

Rules:
- A quote is ONE sentence copied word for word from the page you name. Never join two columns or two
  sentences, never fix typos. The page must be one of the pages you were given.
- Conditions, roles and collection methods must be words from the lists below. If a result's conditions
  do not fit the lists (for example a real-world task with no matching benchmark), leave that result out.
- LIBERO suites: benchmark LIBERO, suite LIBERO-Spatial/LIBERO-Object/LIBERO-Goal/LIBERO-Long/LIBERO-90,
  embodiment Franka Emika Panda. CALVIN uses Franka Emika Panda. SIMPLER uses Google Robot or WidowX 250.
- model in a result is the policy that was evaluated (RT-1, Octo, OpenVLA), never a benchmark such as SIMPLER.
- In a table, 'Ours' or 'Our method' means the model this paper presents: use its real name.
- Use a model's name as other papers would, such as "OpenVLA" or "Octo", not a row label with settings.
  Variants that the paper names separately (such as "OpenVLA-OFT") are separate models.
- Give trials only when the paper states the number of trials or episodes, with the sentence that says it.
- Call tools only when unsure whether a quote is on the page; never more than a few times per chunk.
- Return empty lists when the pages hold none of a kind. Do not invent anything.
"""


# --- the agent ------------------------------------------------------------------------------------

@dataclass
class Deps:
    """What the validator needs to check one chunk."""

    chunk: Chunk
    cells: dict[tuple[int, int], Cell]
    terms: Terms
    dropped: list[str] = field(default_factory=list)  # facts that failed their checks after every retry


def _quote_ok(doc, pages: list[int], q: Quote) -> str | None:
    if q.page not in pages:
        return f"page {q.page} is not one of the pages you were given ({pages})"
    if not find_quote(doc.pages[q.page - 1], q.quote):
        return f"page {q.page}: {q.quote!r} is not on that page word for word"
    return None


def _num(x: str) -> float | None:
    try:
        return float(x.replace(",", "").rstrip("%"))
    except ValueError:
        return None


def _fix_cell(cells: dict, r: ResultFact) -> None:
    """The model often reads the right number but gives an id next to it. When the number it states sits
    within two ids of the one it gave, point at the nearest such cell instead."""
    want = _num(r.value)
    cell = cells.get((r.page, r.cell))
    if want is None or (cell is not None and _num(cell.value) == want):
        return
    near = sorted((c for (pg, _), c in cells.items()
                   if pg == r.page and _num(c.value) == want and abs(c.id - r.cell) <= 2),
                  key=lambda c: abs(c.id - r.cell))
    if near and (len(near) == 1 or abs(near[0].id - r.cell) < abs(near[1].id - r.cell)):
        r.cell = near[0].id  # only a clear nearest match: a number further away may be another row


DEFAULT_EMBODIMENT = {"libero": "Franka Emika Panda", "calvin": "Franka Emika Panda"}


def _value_ok(cells: dict, r: ResultFact) -> str | None:
    _fix_cell(cells, r)
    cell = cells.get((r.page, r.cell))
    if cell is None:
        return f"page {r.page} has no number tagged ⟨{r.cell}⟩"
    try:
        if abs(float(cell.value.replace(",", "")) - float(r.value.replace(",", "").rstrip("%"))) > 1e-9:
            return f"the number tagged ⟨{r.cell}⟩ on page {r.page} is {cell.value}, not {r.value}"
    except ValueError:
        return f"value {r.value!r} is not a number"
    return None


def audit(deps: Deps, out: ChunkFacts) -> tuple[ChunkFacts, list[str]]:
    """The facts that pass every check, and what is wrong with the others."""
    t, keep, problems = deps.terms, ChunkFacts(), []
    with pdfplumber.open(deps.chunk.document) as doc:
        pages = deps.chunk.pages
        for m in out.models:
            if why := _quote_ok(doc, pages, m):
                problems.append(f"model {m.name}: {why}")
            else:
                keep.models.append(m)
        for d in out.datasets:
            why = _quote_ok(doc, pages, d)
            if not why and not any(t.iri("collection", c) for c in d.collection):
                why = f"collection {d.collection} has no word from the collection list"
            if why:
                problems.append(f"dataset {d.name}: {why}")
            else:
                keep.datasets.append(d)
        for f in out.training:
            why = _quote_ok(doc, pages, f)
            if not why and not t.iri("role", f.role):
                why = f"role {f.role!r} is not a word from the role list"
            if why:
                problems.append(f"training {f.model} on {f.dataset}: {why}")
            else:
                keep.training.append(f)
        for r in out.results:
            bench = (t.iri("benchmark", r.benchmark) or "").rsplit("/", 1)[-1]
            if bench in ("libero", "calvin", "simpler") and not t.iri("task", r.task):
                r.task = "Robot manipulation"  # what these benchmarks test; the model often leaves it out
            if not t.iri("embodiment", r.embodiment) and bench in DEFAULT_EMBODIMENT:
                r.embodiment = DEFAULT_EMBODIMENT[bench]
            why = _value_ok(deps.cells, r)
            if not why and (t.iri("benchmark", r.model) or not r.model.strip()):
                why = (f"model {r.model!r} is a benchmark, not a model: give the policy this number belongs to "
                       "(the row or column label of the table, such as RT-1-X or Octo-Base)")
            for group, word in (("task", r.task), ("benchmark", r.benchmark), ("embodiment", r.embodiment)):
                if not why and not t.iri(group, word):
                    why = f"{group} {word!r} is not a word from the {group} list"
            if not why and not (t.iri("benchmark", r.suite)):
                why = f"suite {r.suite!r} is not a word from the benchmark list"
            if not why and r.perturbation and not t.iri("perturbation", r.perturbation):
                why = f"perturbation {r.perturbation!r} is not a word from the perturbation list"
            if not why and r.trials_quote is not None:
                why = _quote_ok(doc, pages, r.trials_quote)
            if why:
                problems.append(f"result {r.model} = {r.value}: {why}")
            else:
                keep.results.append(r)
    return keep, problems


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Deps, ChunkFacts]:
    """The chunk agent. With the kDB root it can also call find_quote, find_value and check_pages."""
    agent = Agent(model, deps_type=Deps, output_type=ChunkFacts, instructions=INSTRUCTIONS, retries=RETRIES,
                  toolsets=[toolset(root)] if root is not None else [], model_settings=settings or None)

    @agent.output_validator
    def evidence_is_where_it_says(ctx: RunContext[Deps], out: ChunkFacts) -> ChunkFacts:
        keep, problems = audit(ctx.deps, out)
        if problems and ctx.retry < ctx.max_retries:
            raise ModelRetry("Some facts are wrong. Fix or drop them and return ALL facts again:\n- "
                             + "\n- ".join(problems))
        if problems:  # out of retries: write only what passed
            ctx.deps.dropped.extend(problems)
            print(f"  dropped {len(problems)} facts that still failed their checks", file=sys.stderr)
        return keep

    return agent


# --- the paper -----------------------------------------------------------------------------------

@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: ChunkFacts
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only
    notes: list[str] = field(default_factory=list)  # what was skipped, and why


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def chunks(texts: list[PageText], pages_per_chunk: int, budget: int):
    """Runs of pages, as many as fit the budget up to pages_per_chunk; a page too long alone is cut."""
    i = 0
    while i < len(texts):
        take = []
        for t in texts[i:i + pages_per_chunk]:
            if take and guard.estimate(_prompt(take + [t])) > budget:
                break
            take.append(t)
        prompt = _prompt(take)
        if guard.estimate(prompt) > budget:  # one huge page: keep its start, say so
            keep = int(len(prompt) * budget / guard.estimate(prompt) * 0.95)
            prompt = prompt[:keep] + "\n[... the rest of this page is cut to fit the context ...]"
        yield [t.page for t in take], prompt
        i += len(take)


def _prompt(texts: list[PageText]) -> str:
    return "\n".join(f"=== page {t.page} ===\n{t.text}" for t in texts)


def known_entities(ctx: Context) -> tuple[list[str], list[str]]:
    return ([r["title"] for r in _rows(ctx, "models")], [r["title"] for r in _rows(ctx, "datasets")])


def ingest(ctx: Context, pdf: Path, agent: Agent[Deps, ChunkFacts], context: int, pages_per_chunk: int = 3,
           origin: str | None = None) -> Ingested:
    paper = register(ctx, pdf, origin)
    texts = read_pdf(paper.pdf)
    cells = {(c.page, c.id): c for t in texts for c in t.cells.values()}
    terms = Terms.load(ctx.root)
    models, datasets = known_entities(ctx)
    header = (f"Paper: {paper_title(paper.pdf)} (arXiv {paper.arxiv_id})\n"
              f"Models already in the kDB (use these names when they match): {', '.join(models) or 'none'}\n"
              f"Datasets already in the kDB (use these names when they match): {', '.join(datasets) or 'none'}\n"
              f"Words you may use:\n{terms.menu()}\n\n")
    budget = int(context * guard.SHARE) - PROMPT_RESERVE - guard.estimate(header)
    jobs = []
    for pages, text in chunks(texts, pages_per_chunk, budget):
        guard.check(header + text, context)
        jobs.append((pages, header + text))
    notes, dropped = [], []
    outs = asyncio.run(_read_all(agent, paper, jobs, cells, terms, notes, dropped))
    facts = ChunkFacts()
    for out in outs:  # in page order, whatever order the chunks finished in
        if out is not None:
            facts.extend(out)
    rows, more = write_rows(ctx, paper, facts, cells, terms)
    log = ctx.root.parent / "ingest-logs" / f"{paper.arxiv_id}.txt"
    log.parent.mkdir(exist_ok=True)
    log.write_text("\n".join(["# dropped after every retry"] + dropped + ["", "# notes"] + notes + more) + "\n")
    if dropped:
        more = more + [f"{len(dropped)} facts dropped; reasons in {log}"]
    return Ingested(paper, facts, rows, check(ctx, rows), notes + more)


async def _read_all(agent, paper, jobs, cells, terms, notes, dropped):
    """Every chunk, PARALLEL at a time. The lake is written once, after all of them."""
    gate = asyncio.Semaphore(PARALLEL)
    return await asyncio.gather(*(_read_chunk(agent, paper, pages, prompt, cells, terms, notes, dropped, gate)
                                  for pages, prompt in jobs))


async def _read_chunk(agent, paper, pages, prompt, cells, terms, notes, dropped, gate):
    async with gate:
        where = f"pages {pages[0]}-{pages[-1]}"
        print(f"  {where} ...", file=sys.stderr, flush=True)
        for attempt in range(CHUNK_ATTEMPTS):
            deps = Deps(Chunk(paper.pdf, pages), cells, terms)
            try:
                out = (await asyncio.wait_for(agent.run(prompt, deps=deps, usage_limits=LIMITS), CHUNK_TIMEOUT)).output
            except asyncio.TimeoutError:  # a request that hangs, or a model going round in circles
                if attempt + 1 < CHUNK_ATTEMPTS:
                    print(f"    {where}: no answer in {CHUNK_TIMEOUT}s; trying again", file=sys.stderr, flush=True)
                    continue
                notes.append(f"{where}: no answer in {CHUNK_TIMEOUT}s, {CHUNK_ATTEMPTS} times; nothing taken")
                return None
            except AgentRunError as e:  # one bad chunk should not lose the whole paper
                status = getattr(e, "status_code", None)
                if status in (401, 402, 403):  # a bad key or no credit: every chunk would fail
                    raise
                transient = status in (408, 429, 500, 502, 503, 504) or "finish_reason" in str(e) \
                    or "Invalid response" in str(e)
                if transient and attempt + 1 < CHUNK_ATTEMPTS:
                    print(f"    {where}: the provider failed; trying again", file=sys.stderr, flush=True)
                    await asyncio.sleep(5 * (attempt + 1))
                    continue
                notes.append(f"{where}: the model run failed ({str(e).splitlines()[0][:200]}); nothing taken")
                return None
            dropped.extend(f"{where}: {d}" for d in deps.dropped)
            print(f"    {where}: {len(out.models)} models, {len(out.datasets)} datasets, {len(out.training)} training, "
                  f"{len(out.results)} results", file=sys.stderr, flush=True)
            return out
        return None


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


# --- write_rows: facts into rows -----------------------------------------------------------------

def slug(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).replace("π", "pi").replace("Π", "pi").lower()
    return re.sub(r"[^0-9a-z]+", "-", s).strip("-") or "x"


def _rows(ctx: Context, table: str) -> list[dict]:
    cur = ctx.lake.con.execute(f"SELECT * FROM {_ident(table)}")
    names = [d[0] for d in cur.description]
    out = []
    for values in cur.fetchall():
        row = dict(zip(names, values))
        if isinstance(row.get("evidence"), str):
            row["evidence"] = json.loads(row["evidence"])
        out.append(row)
    return out


def _clean(name: str) -> str:
    """A name without citation brackets and stray spaces: 'Octo (fine-tuned) [49]' stays readable."""
    return re.sub(r"\s*\[[\d,\s–-]+\]", "", name).strip(" *†‡")


@dataclass
class Entity:
    table: str
    iri: str
    title: str
    aliases: list[str]
    old: dict | None = None  # the stored row, when there is one
    description: str | None = None
    evidence: list[dict] = field(default_factory=list)  # new refs from this paper
    extra: dict = field(default_factory=dict)  # model_class, collection, embodiments, tasks


LOOSE_WORDS = {"dataset", "datasets", "data", "the", "demonstrations", "demos", "benchmark", "model"}


def loose(name: str) -> str:
    """A name with parentheses and filler words dropped: 'the Open X-Embodiment dataset (OXE)' -> openxembodiment."""
    words = [w for w in re.sub(r"\(.*?\)|\[.*?\]", " ", name).split() if w.lower() not in LOOSE_WORDS]
    return normalize_name(" ".join(words)) if words else normalize_name(name)


class Index:
    """Every paper, model and dataset by normalized title and alias, so one entity gets one row."""

    def __init__(self, ctx: Context):
        self.by_name: dict[str, Entity] = {}
        self.by_loose: dict[str, Entity] = {}
        for table in ("papers", "models", "datasets"):
            for r in _rows(ctx, table):
                e = Entity(table, r["iri"], r["title"], list(r.get("aliases") or []), old=r)
                self._add(e)

    def _add(self, e: Entity) -> None:
        for n in [e.title, *e.aliases]:
            self.by_name.setdefault(normalize_name(n), e)
            self.by_loose.setdefault(loose(n), e)

    def find(self, *names: str) -> Entity | None:
        for n in names:
            e = self.by_name.get(normalize_name(n))
            if e is not None:
                return e
        return None

    def find_loose(self, name: str) -> Entity | None:
        return self.find(name) or self.by_loose.get(loose(name))

    def get_or_make(self, table: str, base: str, name: str, aliases: list[str]) -> Entity | None:
        """The entity these names belong to; a new one when none matches. None when the name is
        already another kind of entity (a model named like a dataset), which would break one-row-per-entity."""
        e = self.find(name, *aliases)
        if e is not None:
            if e.table != table:
                return None
        else:
            e = Entity(table, f"{base}{table}/{slug(name)}", name, [])
        for a in [name, *aliases]:
            owner = self.find(a)
            if owner is not None and owner is not e:
                continue  # that name belongs to another entity: do not claim it
            if normalize_name(a) != normalize_name(e.title) and \
                    normalize_name(a) not in {normalize_name(x) for x in e.aliases}:
                e.aliases.append(a)
        self._add(e)
        return e


class Marks:
    """Evidence for this paper: each quote or value gets a bbox and a highlight."""

    def __init__(self, paper: Paper):
        self.paper = paper
        self.doc = pdfplumber.open(paper.pdf)
        self.marks: list[tuple] = []

    def quote(self, q: Quote, comment: str) -> dict | None:
        spans = find_quote(self.doc.pages[q.page - 1], q.quote)
        if not spans:
            return None
        return self._add(q.page, "quote", q.quote, spans[0], comment)

    def value(self, cell: Cell, comment: str) -> dict:
        return self._add(cell.page, "value", cell.value, cell.bbox, comment)

    def _add(self, page: int, kind: str, text: str, bbox: list[float], comment: str) -> dict:
        ref = {"sha256": self.paper.sha256, "page": page, "bbox": bbox, kind: text}
        self.marks.append((page, text, comment, bbox, ref))
        return ref

    def write(self, ctx: Context) -> set[int]:
        """Highlight every mark in annotated/<arxiv-id>.pdf and register that copy. Returns the ids
        of refs that could not be highlighted, which must not be written."""
        self.doc.close()
        if not self.marks:
            return set()
        dst = ctx.root / "annotated" / self.paper.pdf.name
        found = highlight(self.paper.pdf, dst, [m[:4] for m in self.marks])
        RegisterMedia().submit(ctx, {"path": str(dst), "origin": "kdb ingest: evidence highlights",
                                     "annotates": self.paper.sha256})
        return {id(m[4]) for m, ok in zip(self.marks, found) if not ok}


def _same(a: dict, b: dict) -> bool:
    keys = ("sha256", "page", "quote", "value")
    return all(a.get(k) == b.get(k) for k in keys)


def _merged_evidence(old: list[dict], new: list[dict]) -> list[dict]:
    """Old evidence first and in its order (contested rows point at indexes), new refs appended once."""
    out = list(old)
    for r in new:
        if not any(_same(r, o) for o in out):
            out.append(r)
    return out


def _upsert(ctx: Context, table: str, rows: list[dict], notes: list[str]) -> list[str]:
    """Dry-run, drop any row the action refuses (noting why), then submit. Returns <table>/<iri>."""
    if not rows:
        return []
    params = {"class_iri": CLASS[table], "rows": rows}
    try:
        plan = UpsertObjects().dry_run(ctx, params)
    except Failed as e:
        bad = {m.split(":", 1)[0].removeprefix("row ").strip() for m in e.messages if m.startswith("row ")}
        notes += [f"{table}: refused {m}" for m in e.messages]
        rows = [r for r in rows if r["iri"] not in bad]
        if not rows or not bad:
            return []
        params = {"class_iri": CLASS[table], "rows": rows}
        plan = UpsertObjects().dry_run(ctx, params)
    UpsertObjects().submit(ctx, params, plan)
    return [f"{table}/{e.iri}" for e in plan.row_edits]


def write_rows(ctx: Context, paper: Paper, facts: ChunkFacts, cells: dict[tuple[int, int], Cell],
               terms: Terms) -> tuple[list[str], list[str]]:
    """Turn the facts into rows of papers, models, datasets, trained_on, results and contested.

    Returns the rows written, as <table>/<iri>, and notes on what was skipped."""
    base, arxiv, notes = ctx.iri_base, paper.arxiv_id, []
    index, marks = Index(ctx), Marks(paper)
    touched: dict[str, Entity] = {}

    # papers: one row, with its full title so it does not take the name of the model it introduces
    title = paper_title(paper.pdf) or f"arXiv {arxiv}"
    paper_row = {"iri": f"{base}papers/{arxiv}", "title": title, "arxiv_id": arxiv,
                 "version": VERSIONS.get(arxiv), "media": paper.sha256}

    # models and datasets: merged by name and alias with what the lake already has
    for m in facts.models:
        e = index.get_or_make("models", base, _clean(m.name), [_clean(a) for a in m.aliases])
        if e is None:
            notes.append(f"model {m.name}: the name already belongs to a paper or dataset row; skipped")
            continue
        e.evidence.append(marks.quote(m, f"model: {e.title}"))
        e.description = e.description or m.description
        if m.is_vla:
            e.extra["model_class"] = terms.by_group["model_class"][0].iri if terms.by_group["model_class"] else None
        touched[e.iri] = e
    for d in facts.datasets:
        e = index.get_or_make("datasets", base, _clean(d.name), [_clean(a) for a in d.aliases])
        if e is None:
            notes.append(f"dataset {d.name}: the name already belongs to a paper or model row; skipped")
            continue
        e.evidence.append(marks.quote(d, f"dataset: {e.title}"))
        e.description = e.description or d.description
        for key, group, words in (("collection", "collection", d.collection), ("embodiments", "embodiment",
                                  d.embodiments), ("tasks", "task", d.tasks)):
            iris = [x for x in (terms.iri(group, w) for w in words) if x]
            if iris:
                e.extra[key] = sorted(set(e.extra.get(key, []) + iris))
        touched[e.iri] = e

    # trained_on: both ends must be rows
    training: dict[str, dict] = {}
    for f in facts.training:
        mo = index.find_loose(_clean(f.model)) or index.get_or_make("models", base, _clean(f.model), [])
        ds = index.find_loose(_clean(f.dataset))
        how = [x for x in (terms.iri("collection", c) for c in f.dataset_collection) if x]
        if ds is None and how:  # a dataset named only in a training sentence: that sentence is its evidence
            ds = index.get_or_make("datasets", base, _clean(f.dataset), [])
            if ds is not None:
                ds.evidence.append(marks.quote(f, f"dataset: {ds.title}"))
                ds.extra["collection"] = sorted(set(ds.extra.get("collection", []) + how))
                touched[ds.iri] = ds
        if mo is None or mo.table != "models" or ds is None or ds.table != "datasets":
            notes.append(f"training {f.model} on {f.dataset}: no dataset row with that name and no collection "
                         "method given; skipped")
            continue
        role = terms.iri("role", f.role)
        iri = f"{base}trained-on/{mo.iri.rsplit('/', 1)[-1]}--{ds.iri.rsplit('/', 1)[-1]}--{role.rsplit('/', 1)[-1]}"
        row = training.setdefault(iri, {"iri": iri, "model": mo.iri, "dataset": ds.iri, "role": role, "new": []})
        row["new"].append(marks.quote(f, f"trained on: {mo.title} / {ds.title}"))
        touched.setdefault(mo.iri, mo)
        touched.setdefault(ds.iri, ds)

    # results: one row per table cell; a model seen only in a table still gets a models row
    results: dict[str, dict] = {}
    for r in facts.results:
        mo = index.get_or_make("models", base, _clean(r.model), [])
        if mo is None:
            notes.append(f"result for {r.model}: the name belongs to a paper or dataset row; skipped")
            continue
        touched.setdefault(mo.iri, mo)
        iri = f"{base}results/{arxiv}/p{r.page}-c{r.cell}"
        if iri in results:
            continue
        cell = cells[(r.page, r.cell)]
        suite = terms.iri("benchmark", r.suite)
        pert = terms.iri("perturbation", r.perturbation)
        ev = [marks.value(cell, f"result: {mo.title}, {terms.label(suite)}")]
        if r.trials is not None and r.trials_quote is not None:
            ev.append(marks.quote(r.trials_quote, f"trials: {mo.title}"))
        trials = r.trials if r.trials is not None and r.trials_quote is not None else None
        results[iri] = {
            "iri": iri, "title": f"{mo.title} on {terms.label(suite)}"
                                 + (f" under {terms.label(pert)}" if pert else "") + f": {cell.value} {r.metric}",
            "model": mo.iri, "task": terms.iri("task", r.task), "benchmark": terms.iri("benchmark", r.benchmark),
            "suite": suite, "embodiment": terms.iri("embodiment", r.embodiment), "perturbation": pert,
            "trials": trials, "trials_reported": trials is not None,
            "value": float(cell.value.replace(",", "")), "metric": r.metric, "evidence": ev}

    # highlights first: a ref that cannot be highlighted is not written
    unmarked = marks.write(ctx)

    def keep(refs: list[dict | None]) -> list[dict]:
        return [r for r in refs if r is not None and id(r) not in unmarked]

    written = _upsert(ctx, "papers", [paper_row], notes)

    for table in ("models", "datasets"):
        rows = []
        for e in touched.values():
            if e.table != table:
                continue
            old = e.old or {}
            row = {"iri": e.iri, "title": old.get("title") or e.title,
                   "aliases": sorted(set(old.get("aliases") or []) | set(e.aliases)) or None,
                   "description": old.get("description") or e.description,
                   "evidence": _merged_evidence(old.get("evidence") or [], keep(e.evidence)) or None}
            for k, v in e.extra.items():
                if table == "datasets" and k in ("collection", "embodiments", "tasks"):
                    v = sorted(set(old.get(k) or []) | set(v))
                elif old.get(k):
                    continue  # keep what an earlier paper set
                row[k] = v
            if table == "datasets" and not row.get("collection") and not old.get("collection"):
                notes.append(f"dataset {e.title}: no collection method found; skipped")
                continue
            rows.append(row)
        written += _upsert(ctx, table, rows, notes)

    old_links = {r["iri"]: r for r in _rows(ctx, "trained_on")}
    rows = []
    for iri, t in training.items():
        ev = _merged_evidence((old_links.get(iri) or {}).get("evidence") or [], keep(t.pop("new")))
        if ev:
            rows.append({**t, "evidence": ev})
    written += _upsert(ctx, "trained_on", rows, notes)

    rows = []
    for iri, r in results.items():
        r["evidence"] = keep(r["evidence"])
        if not r["evidence"] or "value" not in r["evidence"][0]:
            notes.append(f"result {r['title']}: its value could not be highlighted; skipped")
            continue
        if len(r["evidence"]) < 2:  # the trials sentence was lost: do not claim a count
            r["trials"], r["trials_reported"] = None, False
        rows.append(r)
    existing = _rows(ctx, "results")
    written += _upsert(ctx, "results", rows, notes)
    written += _upsert(ctx, "contested", contested(base, paper, rows, existing), notes)
    return written, notes


CONDITIONS = ("model", "task", "benchmark", "suite", "embodiment", "perturbation")


def _metric(m: str | None) -> str:
    return re.sub(r"[^a-z]", "", (m or "").lower().replace("%", ""))


def contested(base: str, paper: Paper, new: list[dict], existing: list[dict]) -> list[dict]:
    """A contested row for each new number that disagrees with an earlier paper's number for the same
    model under the same conditions. Both rows stay; the contested row points at both."""
    out = []
    for r in new:
        for o in existing:
            ev = o.get("evidence") or []
            if not ev or ev[0].get("sha256") == paper.sha256:
                continue  # the same paper: a rewrite, not a dispute
            if any(o.get(c) != r.get(c) for c in CONDITIONS) or _metric(o.get("metric")) != _metric(r.get("metric")):
                continue
            if o.get("value") is None or abs(o["value"] - r["value"]) < 0.05:
                continue
            claim, by = f"{o['iri']}#evidence/0", f"{r['iri']}#evidence/0"
            key = hashlib.sha256(f"{claim} {by}".encode()).hexdigest()[:16]
            out.append({"iri": f"{base}contested/{key}", "claim": claim, "disputed_by": [by],
                        "evidence": [ev[0], r["evidence"][0]]})
    return out
