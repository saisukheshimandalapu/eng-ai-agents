"""ask "<question>": answer from the lake alone, citing evidence for every sentence.

The agent reads rows, never pages, and has no action tools, so it cannot write. Its tools:
  search          rows of papers, models and datasets whose name, alias or description matches words
  results         results of a model and/or under a condition, compact, with the model's name
  training        what a model was trained on, or which models a dataset trained
  contested       disputes recorded between results
  get_object      one full row, with its evidence entries
  sql             a read-only SELECT over the tables, for anything the others do not cover
Every sentence of the answer is a claim naming a row and the indexes of that row's evidence that
support it. The validator sends back a claim whose row or evidence entry does not exist, and a
claim that cites a row the agent never looked at. When the rows do not hold the answer, the agent
says so (answerable false) instead of guessing; refusals are graded too.

Also here: printing the citations, --show (each cited region cut from the annotated PDF with its
highlight), --save (the answer filed as an analyses row) and the SQLite history.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
from kdb_tools.actions import Context
from kdb_tools.actions.base import _ident
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.tools import KdbTools, ToolInputError
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

INSTRUCTIONS = """\
You answer questions about vision-language-action (VLA) robot models using ONLY rows of a knowledge base:
papers, models, datasets, trained_on links, results and contested claims. You never see the papers themselves.

How to work:
1. Find the rows: search by name for models, datasets and papers; use results and training for numbers and
   training data; use sql only when those do not fit. Then get_object on each row you will cite, to see its
   evidence entries.
2. Write the answer as claims. Each claim is ONE short plain sentence, with no iris, brackets or citation marks
   in its text (citations are printed for you), and names the row it comes from (object = the
   row's iri) and the indexes of that row's evidence entries that support it. Cite only rows you fetched.
3. A result holds only under its conditions (task, benchmark, suite, embodiment, perturbation, trials). Always
   say the suite, and never compare numbers measured under different conditions as if they were comparable.
4. Several papers often report a number for the same model and suite: the paper that introduced the model,
   and other papers that re-ran it, sometimes in a special setting (little training data, a variant, a
   perturbation). Report each number with the paper it comes from, the introducing paper's number first, and
   say when a number comes from another paper's re-run. Never give one paper's number as the only answer
   when results shows several.
5. If a contested row involves a result you cite, say that sources disagree and cite both.
6. If the rows do not answer the question, set answerable to false and say in note what is missing. Do not
   answer from general knowledge, and do not guess. A partial answer is fine if you say what is missing.
Be brief: answer in as few claims as the question needs.
"""


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, or only partly, what is missing")


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
        except duckdb.Error as e:  # a query that does not run: tell the model, let it try another way
            raise ModelRetry(f"the query failed: {str(e).splitlines()[0]}") from e
    return wrapped


class Reader:
    """The lake, read-only, for the ask agent. Also remembers which rows the agent has looked at."""

    def __init__(self, tools: KdbTools, ctx: Context):
        self.tools, self.ctx, self.seen = tools, ctx, set()

    def rows(self, sql: str, params: list | None = None) -> list[dict]:
        cur = self.ctx.lake.con.execute(sql, params or [])
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def titles(self) -> dict[str, str]:
        out = {}
        for table in ("papers", "models", "datasets"):
            for r in self.rows(f"SELECT iri, title FROM {_ident(table)}"):
                out[r["iri"]] = r["title"]
        return out

    def label(self, iri: str | None) -> str | None:
        """A Term IRI as its last path segment: short and readable, such as libero-long."""
        return iri.rstrip("/").rsplit("/", 1)[-1] if iri else None


def _short(v):
    return [_short(x) for x in v] if isinstance(v, list) else v


def _term_match(column: str, word: str | None) -> tuple[str, list]:
    if not word:
        return "", []
    w = re.sub(r"[^0-9a-z]+", "-", word.lower()).strip("-")
    return f" AND {column} LIKE ?", [f"%/{w}"]


def make_agent(model, settings: dict | None = None, retries: int = 3) -> Agent[Reader, Answer]:
    agent = Agent(model, deps_type=Reader, output_type=Answer, instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None)

    @agent.tool
    @_retry
    def search(ctx: RunContext[Reader], words: str, kind: str = "any") -> list[dict]:
        """Papers, models and datasets whose title, alias or description contains all the words.
        kind is any, papers, models or datasets. Returns iri, kind, title and a short description."""
        r, out = ctx.deps, []
        tables = ["papers", "models", "datasets"] if kind == "any" else [kind]
        terms = [w for w in re.split(r"\s+", words.strip()) if w]
        for table in tables:
            if table not in ("papers", "models", "datasets"):
                raise ToolInputError("kind is any, papers, models or datasets")
            text = "lower(title || ' ' || coalesce(arxiv_id, ''))" if table == "papers" else \
                "lower(title || ' ' || coalesce(array_to_string(aliases, ' '), '') || ' ' || coalesce(description, ''))"
            cond = " AND ".join([f"{text} LIKE ?"] * len(terms)) or "true"
            cols = "iri, title, arxiv_id AS description" if table == "papers" else "iri, title, description"
            for row in r.rows(f"SELECT {cols} FROM {_ident(table)} WHERE {cond} LIMIT 20",
                              [f"%{t.lower()}%" for t in terms]):
                out.append({"kind": table[:-1], **row})
        return out[:30]

    @agent.tool
    @_retry
    def results(ctx: RunContext[Reader], model: str | None = None, suite: str | None = None,
                benchmark: str | None = None, perturbation: str | None = None, limit: int = 40) -> list[dict]:
        """Results, compact. model is a model's name or iri; suite, benchmark and perturbation are condition
        names such as LIBERO-Long, LIBERO, Camera viewpoint. Any may be left out."""
        r = ctx.deps
        sql, params = ("SELECT r.iri, m.title AS model, r.value, r.metric, r.suite, r.perturbation, r.trials, "
                       "p.arxiv_id AS paper, p.title AS paper_title, r.embodiment FROM results r "
                       "JOIN models m ON m.iri = r.model "
                       "LEFT JOIN papers p ON p.media = json_extract_string(CAST(r.evidence AS JSON), '$[0].sha256') "
                       "WHERE true"), []
        if model:  # loose: OpenVLA-OFT also finds OpenVLA-OFT+ and rows named with settings
            sql += (" AND (m.iri = ? OR lower(m.title || '|' || array_to_string(coalesce(m.aliases, []), '|')) "
                    "LIKE ('%' || lower(?) || '%'))")
            params += [model, model]
        for col, word in (("r.suite", suite), ("r.benchmark", benchmark), ("r.perturbation", perturbation)):
            s, p = _term_match(col, word)
            sql += s
            params += p
        out = r.rows(sql + f" ORDER BY m.title, r.suite LIMIT {int(min(limit, 100))}", params)
        for row in out:
            for c in ("suite", "embodiment", "perturbation"):
                row[c] = r.label(row[c])
        return out

    @agent.tool
    @_retry
    def training(ctx: RunContext[Reader], model: str | None = None, dataset: str | None = None) -> list[dict]:
        """trained_on links: what a model was trained on, or which models a dataset trained (names or iris)."""
        r = ctx.deps
        sql = ("SELECT t.iri, m.title AS model, d.title AS dataset, t.role FROM trained_on t JOIN models m ON m.iri = t.model "
               "JOIN datasets d ON d.iri = t.dataset WHERE true")
        params = []
        for alias, word in (("m", model), ("d", dataset)):
            if word:
                sql += f" AND ({alias}.iri = ? OR lower({alias}.title) = lower(?))"
                params += [word, word]
        out = r.rows(sql + " LIMIT 60", params)
        for row in out:
            row["role"] = r.label(row["role"])
        return out

    @agent.tool
    @_retry
    def contested(ctx: RunContext[Reader]) -> list[dict]:
        """Every recorded dispute: a claim (row#evidence/i) and the rows that dispute it."""
        return ctx.deps.rows("SELECT iri, claim, disputed_by FROM contested LIMIT 100")

    @agent.tool
    @_retry
    def get_object(ctx: RunContext[Reader], iri: str) -> dict | None:
        """The full row with this iri, from whichever table holds it, including its numbered evidence entries."""
        row = ctx.deps.tools.get_object(iri)
        if row is not None:
            ctx.deps.seen.add(iri)
            ev = row.get("evidence") or []
            if isinstance(ev, str):
                ev = json.loads(ev)
            row["evidence"] = [{"index": i, "page": e.get("page"), "quote": e.get("quote"), "value": e.get("value")}
                               for i, e in enumerate(ev)]
        return row

    @agent.tool
    @_retry
    def sql(ctx: RunContext[Reader], query: str) -> list[dict]:
        """A read-only SELECT over the tables papers, models, datasets, trained_on, results, contested,
        analyses. Condition columns hold term IRIs ending in a slug, such as .../benchmarks/libero-long."""
        q = query.strip().rstrip(";")
        if not re.match(r"(?is)^(select|with)\b", q) or ";" in q or \
                re.search(r"(?i)\b(insert|update|delete|drop|create|alter|attach|copy|pragma|install|load)\b", q):
            raise ToolInputError("only one read-only SELECT is allowed")
        return [{k: _short(v) for k, v in row.items()} for row in ctx.deps.rows(q + " LIMIT 100" if "limit" not in q.lower() else q)]

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[Reader], answer: Answer) -> Answer:
        if answer.answerable and not answer.claims:
            raise ModelRetry("an answer needs at least one claim; if the rows do not answer it, set answerable false")
        for c in answer.claims:
            row = ctx.deps.tools.get_object(c.object)
            if row is None:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist")
            if c.object not in ctx.deps.seen:
                raise ModelRetry(f"call get_object on {c.object} before citing it, to check its evidence entries")
            entries = row.get("evidence") or []
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                raise ModelRetry(f"{c.object} has no {', '.join(unknown)}; it has {len(entries)} evidence entries")
        return answer

    return agent


def answer(agent: Agent[Reader, Answer], ctx: Context, question: str, attempts: int = 4):
    """The model's run: .output is the Answer, .usage the tokens it took. A provider that fails mid-answer
    (OpenRouter's finish_reason 'error', a 5xx or a 429) is tried again, as ingest does."""
    import time
    from pydantic_ai.exceptions import AgentRunError
    for attempt in range(attempts):
        try:
            return agent.run_sync(question, deps=Reader(KdbTools(ctx.root, ctx=ctx), ctx))
        except AgentRunError as e:
            status = getattr(e, "status_code", None)
            transient = status in (408, 429, 500, 502, 503, 504) or "finish_reason" in str(e) \
                or "Invalid response" in str(e)
            if not transient or attempt + 1 == attempts:
                raise
            print("the provider failed; trying again", file=sys.stderr, flush=True)
            time.sleep(3 * (attempt + 1))


# --- citations, --show, --save, history ------------------------------------------------------------

def citations(ctx: Context, out: Answer) -> list[dict]:
    """Every cited evidence entry, resolved to its paper: one dict per claim and entry."""
    papers = {r[0]: (r[1], r[2]) for r in ctx.lake.con.execute("SELECT media, arxiv_id, title FROM papers").fetchall()}
    tools = KdbTools(ctx.root, ctx=ctx)
    found = []
    for n, c in enumerate(out.claims, 1):
        row = tools.get_object(c.object) or {}
        ev = row.get("evidence") or []
        if isinstance(ev, str):
            ev = json.loads(ev)
        for i in c.evidence:
            e = ev[i]
            arxiv, title = papers.get(e.get("sha256"), (None, None))
            found.append({"claim": n, "row": c.object, "index": i, "arxiv": arxiv, "paper": title, **e})
    return found


def render(out: Answer, cites: list[dict]) -> str:
    if not out.answerable:
        return "The kDB does not contain the answer." + (f"\n{out.note}" if out.note else "")
    lines = []
    for n, c in enumerate(out.claims, 1):
        text = re.sub(r"\s*【[^】]*】|\s*\[(?:https?://|row )[^\]]*\]", "", c.text).strip()
        lines.append(f"{text} [{n}]")
    lines.append("")
    for x in cites:
        what = f'"{x["quote"]}"' if x.get("quote") else f'value {x.get("value")}'
        lines.append(f'[{x["claim"]}] {x["paper"] or x["sha256"][:12]} (arXiv {x["arxiv"]}), p. {x["page"]}: {what}')
        lines.append(f'    row {x["row"]}#evidence/{x["index"]}')
    if out.note:
        lines.append(f"\nNote: {out.note}")
    return "\n".join(lines)


def show(ctx: Context, cites: list[dict], out_dir: Path, open_them: bool = True) -> list[Path]:
    """Each cited region cut from the annotated PDF, with its box drawn, as a PNG."""
    import pdfplumber
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for n, x in enumerate(cites, 1):
        pdf = ctx.root / "annotated" / f"{x['arxiv']}.pdf"
        if not pdf.exists():
            pdf = ctx.root / "papers" / f"{x['arxiv']}.pdf"
        with pdfplumber.open(pdf) as doc:
            page = doc.pages[x["page"] - 1]
            h = page.height
            x0, y0, x1, y1 = x["bbox"]
            top, bottom = h - y1, h - y0
            crop = page.crop((0, max(0, top - 90), page.width, min(h, bottom + 90)))
            img = crop.to_image(resolution=150)
            img.draw_rect((x0 - 2, top - 2, x1 + 2, bottom + 2), stroke=(220, 30, 30), stroke_width=3, fill=None)
            path = out_dir / f"cite-{x['claim']}-{n}-{x['arxiv']}-p{x['page']}.png"
            img.save(path)
            made.append(path)
    if open_them and made and sys.platform == "darwin":
        subprocess.run(["open", *map(str, made)], check=False)
    return made


ANALYSIS = "https://kdb.aegean.ai/vla/classes/analysis"


def save(ctx: Context, question: str, out: Answer, cites: list[dict]) -> str:
    """The answer as an analyses row: the question, the answer, the rows it drew on and their evidence."""
    if not out.answerable or not out.claims:
        raise ValueError("only an answer with claims can be saved")
    key = hashlib.sha256(question.strip().lower().encode()).hexdigest()[:16]
    evidence = []
    for x in cites:
        ref = {k: x[k] for k in ("sha256", "page", "bbox") if k in x}
        ref.update({k: x[k] for k in ("quote", "value") if x.get(k) is not None})
        if ref not in evidence:
            evidence.append(ref)
    row = {"iri": f"{ctx.iri_base}analyses/{key}", "title": question.strip()[:120], "question": question.strip(),
           "answer": " ".join(c.text for c in out.claims),
           "drew_on": list(dict.fromkeys(c.object for c in out.claims)), "evidence": evidence}
    params = {"class_iri": ANALYSIS, "rows": [row]}
    plan = UpsertObjects().dry_run(ctx, params)
    UpsertObjects().submit(ctx, params, plan)
    return row["iri"]


SCHEMA = """CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY, at TEXT, question TEXT, answerable INTEGER, answer TEXT, citations TEXT,
  model TEXT, input_tokens INTEGER, output_tokens INTEGER, kdb_commit TEXT, lake_snapshot INTEGER, saved_as TEXT)"""


def history_db(project: Path) -> sqlite3.Connection:
    con = sqlite3.connect(project / "history.sqlite")
    con.execute(SCHEMA)
    return con


def kdb_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def record(project: Path, ctx: Context, question: str, out: Answer, cites: list[dict], model: str | None,
           usage, saved_as: str | None) -> int:
    con = history_db(project)
    try:
        cur = con.execute(
            "INSERT INTO history (at, question, answerable, answer, citations, model, input_tokens, output_tokens,"
            " kdb_commit, lake_snapshot, saved_as) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), question, int(out.answerable),
             out.model_dump_json(), json.dumps(cites), model, getattr(usage, "input_tokens", None),
             getattr(usage, "output_tokens", None), kdb_commit(ctx.root), ctx.lake.snapshot(), saved_as))
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def history(project: Path, limit: int = 50) -> list[str]:
    con = history_db(project)
    try:
        rows = con.execute("SELECT id, at, question, answerable, citations, input_tokens, output_tokens, kdb_commit,"
                           " lake_snapshot, saved_as FROM history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    finally:
        con.close()
    out = []
    for id_, at, q, ok, cites, tin, tout, commit, snap, saved in rows:
        n = len(json.loads(cites or "[]"))
        state = f"{n} citations" if ok else "refused: not in the kDB"
        out.append(f"#{id_} {at}  {q}\n    {state}; tokens {tin}+{tout}; kDB {(commit or 'uncommitted')[:10]}, "
                   f"lake snapshot {snap}" + (f"; saved as {saved}" if saved else ""))
    return out
