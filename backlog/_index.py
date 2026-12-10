"""Check the backlog cards and rewrite the index in ``backlog/README.md``.

Run ``uv run --no-project python backlog/_index.py``, as the pre-commit hook does. A card is a
Markdown file under ``backlog/`` that starts with frontmatter. Any other Markdown file there, except
the README and files whose name starts with ``_``, is listed as background. The script also checks
that every relative link in the folder resolves. It exits with status 1 when a check fails or when
it rewrote the index, so the hook fails until the change is staged.

A project is a folder of milestone folders, ``<project>/<n>-<slug>/``, whose cards carry an ``id``,
``<n>.<position>``, and a file name that starts with it. The index draws each project as a tree: a
Mermaid graph of its milestones and of the ``blocked_by`` edges between its cards, and a table of
its cards in order.
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby
from pathlib import Path

BACKLOG = Path(__file__).resolve().parent
START = "<!-- backlog-index:start -->"
END = "<!-- backlog-index:end -->"

# Code is stripped before links are read, so `table[i](x)` in a sketch is not taken for a link.
_FENCED_CODE = re.compile(r"^(`{3,}|~{3,}).*?^\1", flags=re.DOTALL | re.MULTILINE)
_INLINE_CODE = re.compile(r"`+[^`\n]*`+")
_LINK = re.compile(r"\]\(([^()\s]+)\)")


class Kind(StrEnum):
  """What a card asks for."""

  TECHNIQUE = "technique"
  FEATURE = "feature"
  FIX = "fix"
  DOCS = "docs"
  DECISION = "decision"
  RESEARCH = "research"
  MAINTENANCE = "maintenance"


class Status(StrEnum):
  """Whether a card can be picked up."""

  READY = "ready"
  NEEDS_RESEARCH = "needs-research"
  NEEDS_DECISION = "needs-decision"
  BLOCKED = "blocked"
  PARKED = "parked"


class Effort(StrEnum):
  """A card's size."""

  XS = "XS"
  S = "S"
  M = "M"
  L = "L"
  XL = "XL"


PRIORITIES = ("1", "2", "3", "4")
REQUIRED = ("title", "kind", "status", "priority", "effort")
LISTS = ("blocked_by", "raised_by")
OPTIONAL = (*LISTS, "id")

_MILESTONE = re.compile(r"(?P<number>[1-9][0-9]*)-[a-z0-9]+(?:-[a-z0-9]+)*")
_ID = re.compile(r"(?P<milestone>[1-9][0-9]*)\.[1-9][0-9]*")

# The style of a project card's node in the Mermaid graph, by status; the legend below the graph names them. Each
# light fill comes with dark text, since a dark theme's light text does not read on it.
_STYLES = {
  Status.READY: "fill:#d7f5d7,stroke:#3c8c3c,color:#1f2328",
  Status.NEEDS_DECISION: "fill:#ffe9a8,stroke:#b08800,color:#1f2328",
  Status.NEEDS_RESEARCH: "fill:#dbe9ff,stroke:#3d6bb3,color:#1f2328",
  Status.BLOCKED: "fill:#eeeeee,stroke:#888888,stroke-dasharray:4 3,color:#1f2328",
  Status.PARKED: "fill:#eeeeee,stroke:#888888,color:#1f2328",
}
_LEGEND = "Green: ready. Yellow: waiting for the maintainer. Blue: needs research. Grey, dashed: blocked. Grey: parked."


@dataclass(frozen=True)
class Card:
  """One card's frontmatter, and its path relative to ``backlog/`` without the ``.md`` suffix."""

  path: str
  title: str
  kind: Kind
  status: Status
  priority: int
  effort: Effort
  blocked_by: tuple[str, ...]
  raised_by: tuple[str, ...]
  id: str | None = None

  @property
  def area(self) -> str:
    """Return the folder the card is in, relative to ``backlog/``."""
    return self.path.rpartition("/")[0] or "."

  @property
  def link(self) -> str:
    """Return a Markdown link to the card, relative to the README."""
    return f"[{_cell(self.title)}]({self.path}.md)"

  @property
  def project(self) -> str | None:
    """Return the project folder of a card in a milestone folder, None for any other card."""
    return self.path.partition("/")[0] if self.id is not None else None

  @property
  def milestone(self) -> str:
    """Return the name of the card's milestone folder, empty for a card outside a project."""
    return self.path.split("/")[1] if self.id is not None else ""

  @property
  def order(self) -> tuple[int, ...]:
    """Return the card's id as numbers, the order of the cards in a project; empty outside one."""
    return tuple(int(part) for part in self.id.split(".")) if self.id is not None else ()


class CardError(ValueError):
  """A card whose frontmatter cannot be read, or a link that does not resolve."""


def _cell(text: str) -> str:
  """Return ``text`` safe for a Markdown table cell."""
  return text.replace("|", r"\|")


def _fields(text: str) -> dict[str, str] | None:
  """Return the frontmatter's fields as raw strings, or None when the text has no frontmatter."""
  lines = text.removeprefix("﻿").splitlines()
  if not lines or not lines[0].startswith("---"):
    return None
  if lines[0] != "---":
    msg = f"the first line is {lines[0]!r}; frontmatter opens with '---' alone"
    raise CardError(msg)
  try:
    end = lines.index("---", 1)
  except ValueError:
    msg = "the frontmatter has no closing '---' line"
    raise CardError(msg) from None
  fields: dict[str, str] = {}
  for number, line in enumerate(lines[1:end], start=2):
    if not line.strip():
      continue
    key, separator, value = line.partition(":")
    key = key.strip()
    if not separator:
      msg = f"frontmatter line {number}, {line!r}, is not 'key: value'"
      raise CardError(msg)
    if key in fields:
      msg = f"frontmatter line {number} repeats {key}"
      raise CardError(msg)
    fields[key] = value.strip()
  return fields


def _list(name: str, value: str) -> tuple[str, ...]:
  """Return the items of an inline list such as ``[a, b]``."""
  if not (value.startswith("[") and value.endswith("]")):
    msg = f"{name} is {value!r}; it must be an inline list such as [a, b]"
    raise CardError(msg)
  return tuple(item.strip() for item in value[1:-1].split(",") if item.strip())


def _choice[C: StrEnum](name: str, value: str, choices: type[C]) -> C:
  """Return ``value`` as a member of ``choices``."""
  try:
    return choices(value)
  except ValueError:
    allowed = ", ".join(member.value for member in choices)
    msg = f"{name} is {value!r}; it must be one of {allowed}"
    raise CardError(msg) from None


def card(path: str, fields: dict[str, str]) -> Card:
  """Return the card at ``path`` from its frontmatter fields, checking every value."""
  missing = [name for name in REQUIRED if name not in fields]
  if missing:
    msg = f"missing {', '.join(missing)}"
    raise CardError(msg)
  unknown = sorted(set(fields) - set(REQUIRED) - set(OPTIONAL))
  if unknown:
    msg = f"unknown field {', '.join(unknown)}"
    raise CardError(msg)
  if not fields["title"]:
    msg = "title is empty"
    raise CardError(msg)
  if fields["priority"] not in PRIORITIES:
    msg = f"priority is {fields['priority']!r}; it must be one of {', '.join(PRIORITIES)}"
    raise CardError(msg)
  status = _choice("status", fields["status"], Status)
  blocked_by = _list("blocked_by", fields.get("blocked_by", "[]"))
  if path in blocked_by:
    msg = "blocked_by names the card itself"
    raise CardError(msg)
  if status is Status.READY and blocked_by:
    msg = f"status is ready, but blocked_by names {', '.join(blocked_by)}; make it blocked or empty the list"
    raise CardError(msg)
  return Card(
    path=path,
    title=fields["title"],
    kind=_choice("kind", fields["kind"], Kind),
    status=status,
    priority=int(fields["priority"]),
    effort=_choice("effort", fields["effort"], Effort),
    blocked_by=blocked_by,
    raised_by=_list("raised_by", fields.get("raised_by", "[]")),
    id=_card_id(path, fields.get("id")),
  )


def _card_id(path: str, value: str | None) -> str | None:
  """Return the id of a card in a project's milestone folder, after checking it against the path; None elsewhere."""
  parts = path.split("/")
  folder = _MILESTONE.fullmatch(parts[1]) if len(parts) >= 3 else None  # noqa: PLR2004 - project/milestone/card
  if folder is not None and len(parts) > 3:  # noqa: PLR2004
    msg = f"a project's card sits directly in its milestone folder {parts[1]}, not in a folder below it"
    raise CardError(msg)
  if folder is None:
    if value is not None:
      msg = "id is only for a card in a project's milestone folder, <project>/<n>-<slug>/"
      raise CardError(msg)
    return None
  if value is None:
    msg = f"a card in the milestone folder {parts[1]} needs an id, {folder['number']}.<position>"
    raise CardError(msg)
  found = _ID.fullmatch(value)
  if found is None or found["milestone"] != folder["number"]:
    msg = f"id is {value!r}; in the milestone folder {parts[1]} it must be {folder['number']}.<position>"
    raise CardError(msg)
  if not parts[2].startswith(f"{value}-"):
    msg = f"the file name must start with the id and a hyphen, {value}-"
    raise CardError(msg)
  return value


def broken_links(file: Path, text: str) -> list[str]:
  """Return the relative link targets in ``text`` that name no file or folder next to ``file``."""
  prose = _INLINE_CODE.sub("", _FENCED_CODE.sub("", text))
  targets = (match.group(1).partition("#")[0] for match in _LINK.finditer(prose))
  return [
    target
    for target in targets
    if target and ":" not in target and not (file.parent / target).exists()  # ":" marks a URL scheme
  ]


def _without_index(text: str) -> str:
  """Return the README's text without its generated index, the lines between the markers."""
  start, end = text.find(START), text.find(END)
  return text if start < 0 or end < start else text[:start] + text[end + len(END) :]


def _heading(text: str, fallback: str) -> str:
  """Return the text's first level-1 heading, or ``fallback`` when it has none."""
  for line in text.splitlines():
    if line.startswith("# "):
      return line[2:].strip()
  return fallback


def read(backlog: Path) -> tuple[list[Card], list[tuple[str, str]], list[str]]:
  """Return the cards, the background documents as (path, heading) pairs, and the errors found."""
  cards: list[Card] = []
  background: list[tuple[str, str]] = []
  errors: list[str] = []
  for file in sorted(backlog.rglob("*.md")):
    relative = file.relative_to(backlog).as_posix()
    text = file.read_text(encoding="utf-8")
    # The README's index is checked by rebuilding it: a stale index links the cards a commit deleted.
    written = _without_index(text) if file == backlog / "README.md" else text
    errors.extend(f"backlog/{relative}: the link {target} does not resolve" for target in broken_links(file, written))
    if file == backlog / "README.md" or file.name.startswith("_"):
      continue
    try:
      fields = _fields(text)
      if fields is None:
        background.append((relative, _heading(text, relative)))
      else:
        cards.append(card(relative.removesuffix(".md"), fields))
    except CardError as error:
      errors.append(f"backlog/{relative}: {error}")
  paths = {each.path for each in cards}
  errors.extend(
    f"backlog/{each.path}.md: blocked_by names {blocker}, which is not a card"
    for each in cards
    for blocker in each.blocked_by
    if blocker not in paths
  )
  return cards, background, errors + _project_errors(cards)


def _project_errors(cards: list[Card]) -> list[str]:
  """Return the projects' layout errors: a shared id or milestone number, or a blocker not earlier in the project."""
  errors: list[str] = []
  places: dict[tuple[str, str], list[str]] = defaultdict(list)
  folders: dict[tuple[str, str], set[str]] = defaultdict(set)
  by_path = {each.path: each for each in cards}
  for each in cards:
    project = each.project
    if project is None or each.id is None:
      continue
    places[project, each.id].append(each.path)
    folders[project, each.milestone.partition("-")[0]].add(each.milestone)
    # a blocker earlier in the order also rules out a cycle within the project
    errors.extend(
      f"backlog/{each.path}.md: blocked_by names {blocker}, which does not come before {each.id} in the project"
      for blocker in each.blocked_by
      if blocker in by_path and by_path[blocker].project == project and by_path[blocker].order >= each.order
    )
  errors.extend(
    f"backlog/{project}: the id {card_id} is shared by {', '.join(found)}"
    for (project, card_id), found in places.items()
    if len(found) > 1
  )
  errors.extend(
    f"backlog/{project}: the milestone folders {', '.join(sorted(names))} share the number {number}"
    for (project, number), names in folders.items()
    if len(names) > 1
  )
  return errors


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
  """Return the lines of a Markdown table."""
  return [
    "| " + " | ".join(header) + " |",
    "|" + "|".join("---" for _ in header) + "|",
    *("| " + " | ".join(row) + " |" for row in rows),
  ]


def _blockers(each: Card, ids: dict[str, str]) -> str:
  """Return the table cell linking a card's blockers: a card of its project by id, any other by its file name."""
  return ", ".join(f"[{ids.get(path, path.rpartition('/')[2])}]({path}.md)" for path in each.blocked_by)


def _milestone_title(folder: str) -> str:
  """Return a milestone folder's title: ``2 · Linking coefficients`` for ``2-linking-coefficients``."""
  number, _, slug = folder.partition("-")
  words = slug.replace("-", " ")
  return f"{number} · {words[:1].upper()}{words[1:]}"


def _node(card_id: str) -> str:
  """Return the name of a card's node in its project's Mermaid graph."""
  return "n" + card_id.replace(".", "_")


def _label(text: str) -> str:
  """Return ``text`` as a quoted Mermaid label."""
  return '"' + text.replace('"', "#quot;") + '"'


def _project(name: str, title: str, cards: list[Card]) -> list[str]:
  """Return a project's section: its milestones and cards as a Mermaid graph, then its cards in order."""
  ordered = sorted(cards, key=lambda each: each.order)
  ids = {each.path: str(each.id) for each in ordered}
  counts = ", ".join(f"{n} {status}" for status in Status if (n := sum(each.status is status for each in ordered)))
  summary = f"{len(ordered)} cards in [`{name}/`]({name}): {counts}."
  open_now = [
    f"[{ids[each.path]}]({each.path}.md)" for each in ordered if each.status not in {Status.BLOCKED, Status.PARKED}
  ]
  if open_now:
    summary += f" Open now: {', '.join(open_now)}."
  graph = ["```mermaid", "flowchart TB"]
  rows: list[tuple[str, ...]] = []
  for milestone, group in groupby(ordered, key=lambda each: each.milestone):
    members = list(group)
    graph.append(f"  subgraph m{milestone.partition('-')[0]}[{_label(_milestone_title(milestone))}]")
    graph += [f"    {_node(ids[each.path])}[{_label(f'{ids[each.path]} {each.title}')}]" for each in members]
    graph.append("  end")
    rows.append((f"**{_cell(_milestone_title(milestone))}**", "", "", "", "", ""))
    rows += [
      (
        f"[{ids[each.path]}]({each.path}.md) {_cell(each.title)}",
        each.kind.value,
        each.status.value,
        str(each.priority),
        each.effort.value,
        _blockers(each, ids),
      )
      for each in members
    ]
  graph += [
    f"  {_node(ids[blocker])} --> {_node(ids[each.path])}"
    for each in ordered
    for blocker in each.blocked_by
    if blocker in ids
  ]
  for status, style in _STYLES.items():
    chosen = [_node(ids[each.path]) for each in ordered if each.status is status]
    if chosen:
      graph += [f"  classDef {status.name.lower()} {style}", f"  class {','.join(chosen)} {status.name.lower()}"]
  graph.append("```")
  return [
    f"## {title}",
    "",
    summary,
    "",
    *graph,
    "",
    _LEGEND,
    "",
    *_table(("Card", "Kind", "Status", "Priority", "Effort", "Blocked by"), rows),
    "",
  ]


def render(cards: list[Card], background: list[tuple[str, str]]) -> str:
  """Return the index: decisions waiting, each project's tree, the other cards by priority, parked, background."""
  ordered = sorted(cards, key=lambda each: (each.priority, each.area, each.title))
  counts = ", ".join(f"{sum(each.status is status for each in cards)} {status}" for status in Status)
  lines = [START, "", f"{len(cards)} cards: {counts}.", ""]

  decisions = [each for each in ordered if each.status is Status.NEEDS_DECISION]
  if decisions:
    lines += ["## Waiting for the maintainer", ""]
    lines += _table(("Card", "Area", "Priority"), [(each.link, each.area, str(each.priority)) for each in decisions])
    lines.append("")

  headings = dict(background)
  for project in sorted({each.project for each in cards if each.project is not None}):
    members = [each for each in cards if each.project == project]
    lines += _project(project, headings.get(f"{project}/README.md", project), members)
  ordered = [each for each in ordered if each.project is None]

  for priority in map(int, PRIORITIES):
    rows = [each for each in ordered if each.priority == priority and each.status is not Status.PARKED]
    if not rows:
      continue
    lines += [f"## Priority {priority}", ""]
    lines += _table(
      ("Card", "Area", "Kind", "Status", "Effort", "Blocked by", "Raised by"),
      [
        (
          each.link,
          each.area,
          each.kind.value,
          each.status.value,
          each.effort.value,
          ", ".join(f"[{path.rpartition('/')[2]}]({path}.md)" for path in each.blocked_by),
          _cell("; ".join(each.raised_by)),
        )
        for each in rows
      ],
    )
    lines.append("")

  parked = [each for each in ordered if each.status is Status.PARKED]
  if parked:
    lines += ["## Parked: outside the scope an ADR sets", ""]
    lines += _table(("Card", "Area", "Effort"), [(each.link, each.area, each.effort.value) for each in parked])
    lines.append("")

  if background:
    lines += ["## Background", ""]
    lines += [f"- [{_cell(heading)}]({path})" for path, heading in background]
    lines.append("")

  lines.append(END)
  return "\n".join(lines)


def main(backlog: Path = BACKLOG) -> int:
  """Check the cards and rewrite the README's index; return 1 when a check fails or the index changed."""
  readme = backlog / "README.md"
  cards, background, errors = read(backlog)
  text = readme.read_text(encoding="utf-8")
  start, end = text.find(START), text.find(END)
  if start < 0 or end < start:
    errors.append(f"backlog/README.md: the index markers {START} and {END} are missing or out of order")
  if errors:
    sys.stderr.write("".join(f"{error}\n" for error in errors))
    return 1
  updated = text[:start] + render(cards, background) + text[end + len(END) :]
  if updated == text:
    return 0
  readme.write_text(updated, encoding="utf-8")
  sys.stderr.write("backlog/README.md: the index was out of date and has been rewritten\n")
  return 1


if __name__ == "__main__":
  sys.exit(main())
