from __future__ import annotations

import re

from langchain_core.tools import tool
from neo4j import GraphDatabase

from app.config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

_repo_root: str | None = None

_WRITE_CLAUSES = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|CALL\s+apoc\.|LOAD\s+CSV)\b",
    re.IGNORECASE,
)


def set_repo_root(repo_root: str) -> None:
    global _repo_root
    _repo_root = repo_root


def _run(query: str, **params) -> list[dict]:
    with _driver.session() as session:
        return [record.data() for record in session.run(query, **params)]


@tool
def search_code(query: str, limit: int = 20) -> str:
    """
    Search the codebase knowledge graph for Code nodes whose id, label
    (display name), or source_file contains the given text (case-insensitive
    substring match). Use this first to find the node id of a function,
    class, or file before calling other tools.
    Arguments:
    - query: text to search for, e.g. a function name, class name, or filename.
    - limit: maximum number of results to return (default 20).
    """
    rows = _run(
        """
        MATCH (n:Code)
        WHERE toLower(n.id) CONTAINS toLower($q)
           OR toLower(n.label) CONTAINS toLower($q)
           OR toLower(n.source_file) CONTAINS toLower($q)
        RETURN n.id AS id, n.label AS label, n.file_type AS file_type,
               n.source_file AS source_file, n.source_location AS source_location,
               n.community AS community
        LIMIT $limit
        """,
        q=query,
        limit=limit,
    )
    if not rows:
        return f"No nodes found matching '{query}'."
    return "\n".join(
        f"- id={r['id']!r} label={r['label']!r} file={r['source_file']}"
        f"@{r['source_location']} community={r['community']}"
        for r in rows
    )


@tool
def get_node_details(node_id: str) -> str:
    """
    Return all stored properties of a single Code node, given its exact id
    (as returned by search_code). Use this to confirm what a node is before
    tracing its relationships.
    Arguments:
    - node_id: the exact 'id' property of the node.
    """
    rows = _run("MATCH (n {id: $id}) RETURN properties(n) AS props, labels(n) AS labels", id=node_id)
    if not rows:
        return f"No node found with id '{node_id}'."
    return f"labels={rows[0]['labels']} properties={rows[0]['props']}"


@tool
def get_relationships(node_id: str, direction: str = "both", rel_type: str = "", limit: int = 30) -> str:
    """
    List the graph relationships connected to a node, e.g. what it CALLS,
    what CALLS it, what it IMPORTS, what CONTAINS it, etc.
    Arguments:
    - node_id: the exact 'id' property of the node.
    - direction: one of 'out' (relationships from this node), 'in'
      (relationships into this node), or 'both' (default).
    - rel_type: optional relationship type to filter by, e.g. 'CALLS',
      'IMPORTS', 'INHERITS'. Leave empty to include all types.
    - limit: maximum number of relationships to return (default 30).
    """
    direction = direction.lower().strip()
    type_filter = f":{rel_type}" if rel_type else ""

    if direction == "out":
        pattern = f"(n {{id: $id}})-[r{type_filter}]->(m)"
    elif direction == "in":
        pattern = f"(m)-[r{type_filter}]->(n {{id: $id}})"
    else:
        pattern = f"(n {{id: $id}})-[r{type_filter}]-(m)"

    rows = _run(
        f"""
        MATCH {pattern}
        RETURN type(r) AS rel_type, m.id AS other_id, m.label AS other_label
        LIMIT $limit
        """,
        id=node_id,
        limit=limit,
    )
    if not rows:
        return f"No {rel_type or ''} relationships found for '{node_id}' in direction '{direction}'."
    return "\n".join(f"- {r['rel_type']} -> {r['other_id']!r} ({r['other_label']})" for r in rows)


@tool
def trace_call_chain(node_id: str, direction: str = "callees", max_depth: int = 3, limit: int = 40) -> str:
    """
    Trace the function call chain starting from a node, following CALLS and
    INDIRECT_CALL relationships up to max_depth hops. Use direction='callees'
    to see what this function eventually calls, or direction='callers' to
    see what eventually calls this function.
    Arguments:
    - node_id: the exact 'id' property of the starting node.
    - direction: 'callees' (default, outgoing calls) or 'callers' (incoming calls).
    - max_depth: maximum hops to traverse (default 3, max 6).
    - limit: maximum number of paths to return (default 40).
    """
    max_depth = min(max_depth, 6)
    pattern = (
        f"(n {{id: $id}})-[:CALLS|INDIRECT_CALL*1..{max_depth}]->(m)"
        if direction == "callees"
        else f"(m)-[:CALLS|INDIRECT_CALL*1..{max_depth}]->(n {{id: $id}})"
    )
    rows = _run(
        f"""
        MATCH path = {pattern}
        RETURN [node IN nodes(path) | node.id] AS chain
        LIMIT $limit
        """,
        id=node_id,
        limit=limit,
    )
    if not rows:
        return f"No {direction} call chain found for '{node_id}'."
    return "\n".join(" -> ".join(r["chain"]) for r in rows)


@tool
def get_architecture_overview() -> str:
    """
    Summarize the overall shape of the codebase graph: node/relationship
    type counts, number of communities (clusters of related code), and the
    largest communities with sample members. Use this for broad questions
    like 'what does this codebase look like' or 'what are the main modules'.
    """
    counts = _run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS cnt ORDER BY cnt DESC")
    rel_counts = _run("MATCH ()-[r]->() RETURN type(r) AS rel_type, count(*) AS cnt ORDER BY cnt DESC")
    communities = _run(
        """
        MATCH (n:Code)
        WITH n.community AS community, collect(n.id)[0..6] AS sample, count(*) AS size
        RETURN community, size, sample
        ORDER BY size DESC
        LIMIT 10
        """
    )

    lines = ["Node counts by label:"]
    lines += [f"  {r['label']}: {r['cnt']}" for r in counts]
    lines.append("Relationship counts by type:")
    lines += [f"  {r['rel_type']}: {r['cnt']}" for r in rel_counts]
    lines.append("Largest communities (id, size, sample members):")
    lines += [f"  #{r['community']} (size={r['size']}): {r['sample']}" for r in communities]
    return "\n".join(lines)


@tool
def get_source_snippet(node_id: str, context_lines: int = 6) -> str:
    """
    Read the actual source code around where a node is defined, using the
    repo path the graph was built from. Only works if the node has a
    source_file and source_location (e.g. 'L42') recorded.
    Arguments:
    - node_id: the exact 'id' property of the node.
    - context_lines: number of lines to show before and after the target line (default 6).
    """
    if not _repo_root:
        return "No repo_root configured for this session; cannot read source files."

    rows = _run("MATCH (n {id: $id}) RETURN n.source_file AS file, n.source_location AS loc", id=node_id)
    if not rows or not rows[0]["file"] or not rows[0]["loc"]:
        return f"No source location recorded for '{node_id}'."

    file_rel, loc = rows[0]["file"], rows[0]["loc"]
    match = re.match(r"L(\d+)", loc)
    if not match:
        return f"Unrecognized source_location format: {loc!r}"
    line_no = int(match.group(1))

    from pathlib import Path

    target = (Path(_repo_root) / file_rel).resolve()
    if not str(target).startswith(str(Path(_repo_root).resolve())):
        return "Refusing to read outside repo_root."
    if not target.is_file():
        return f"File not found: {file_rel}"

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(0, line_no - 1 - context_lines)
    end = min(len(lines), line_no + context_lines)
    snippet = "\n".join(f"{i + 1}: {lines[i]}" for i in range(start, end))
    return f"{file_rel} around line {line_no}:\n{snippet}"


@tool
def run_read_cypher(query: str, limit: int = 50) -> str:
    """
    Run a read-only Cypher query against the codebase graph for questions
    the other tools can't answer directly. Only MATCH/RETURN-style read
    queries are allowed; write clauses (CREATE, MERGE, DELETE, SET, REMOVE,
    DROP) are rejected. Always include a RETURN and a reasonable LIMIT.
    Arguments:
    - query: the Cypher query to run.
    - limit: safety cap applied if the query doesn't already limit results (default 50).
    """
    if _WRITE_CLAUSES.search(query):
        return "Rejected: only read-only Cypher queries are allowed."
    if "limit" not in query.lower():
        query = f"{query.rstrip(';')} LIMIT {limit}"
    try:
        rows = _run(query)
    except Exception as e:
        return f"Query failed: {e}"
    if not rows:
        return "Query returned no results."
    return "\n".join(str(r) for r in rows[:limit])


ALL_TOOLS = [
    search_code,
    get_node_details,
    get_relationships,
    trace_call_chain,
    get_architecture_overview,
    get_source_snippet,
    run_read_cypher,
]
