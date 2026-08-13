from pathlib import Path

from graphify.build import build_from_json
from graphify.cluster import cluster
from graphify.detect import detect
from graphify.export import push_to_neo4j
from graphify.extract import collect_files, extract

from app.config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER


def build_and_push(repo_path: str) -> dict:
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")

    detected = detect(root)
    code_files: list[Path] = []
    for f in detected.get("files", {}).get("code", []):
        p = Path(f)
        code_files.extend(collect_files(p) if p.is_dir() else [p])

    if not code_files:
        raise ValueError(f"No code files found under {root}")

    extraction = extract(code_files, cache_root=root)
    graph = build_from_json(extraction, root=str(root), directed=False)
    if graph.number_of_nodes() == 0:
        raise ValueError("Extraction produced no nodes")

    communities = cluster(graph)
    pushed = push_to_neo4j(graph, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, communities=communities)

    return {
        "repo_path": str(root),
        "files_scanned": len(code_files),
        "nodes_extracted": graph.number_of_nodes(),
        "edges_extracted": graph.number_of_edges(),
        "communities": len(communities),
        "nodes_pushed": pushed.get("nodes", 0),
        "edges_pushed": pushed.get("edges", 0),
    }
