from dataclasses import dataclass, field

from .text import Document, normalize

NODE_TYPES = {
    "Policy",
    "Role",
    "ProcessStep",
    "Form",
    "DocumentItem",
    "Deadline",
    "Currency",
    "Matter",
    "Condition",
}

PREDICATES = {
    "HAS_STEP",
    "NEXT_STEP",
    "REQUIRES_ROLE",
    "APPROVES",
    "REQUIRES_FORM",
    "REQUIRES_DOCUMENT",
    "HAS_DEADLINE",
    "HAS_CONDITION",
    "HANDLED_BY",
    "REFERENCES",
    "USES_CURRENCY",
    "APPLIES_TO",
    "PROHIBITS",
    "SUSPENDS",
    "INVALIDATES",
}


class GraphError(ValueError):
    pass


@dataclass
class Node:
    id: str
    type: str
    name: str
    aliases: list[str] = field(default_factory=list)


@dataclass
class Edge:
    subject: str
    predicate: str
    object: str
    doc: str
    section: str
    quote: str


@dataclass
class Graph:
    nodes: dict[str, Node]
    edges: list[Edge]
    adjacency: dict[str, list[int]]
    sections: dict[tuple[str, str], tuple[int, int, str]]
    alias_index: list[tuple[str, str]]

    def link(self, question: str) -> list[str]:
        q = normalize(question)
        found: list[str] = []
        for alias, node_id in self.alias_index:
            if alias and alias in q and node_id not in found:
                found.append(node_id)
        return found

    def subgraph(self, seeds: list[str], hops: int) -> tuple[list[str], list[int]]:
        visited = set(seeds)
        frontier = list(seeds)
        edges: set[int] = set()
        expandable = {"Policy", "ProcessStep", "Condition", "Matter", "Form", "DocumentItem"}
        for depth in range(hops):
            next_frontier = []
            for node_id in frontier:
                if depth > 0 and self.nodes[node_id].type not in expandable:
                    continue
                for edge_idx in self.adjacency.get(node_id, []):
                    edge = self.edges[edge_idx]
                    if edge.predicate == "REFERENCES" and edge.subject != node_id:
                        continue
                    edges.add(edge_idx)
                    for other in (edge.subject, edge.object):
                        if other not in visited:
                            visited.add(other)
                            next_frontier.append(other)
            frontier = next_frontier
        return sorted(visited), sorted(edges)

    def evidence_sections(self, edge_idxs: list[int]) -> list[str]:
        keys = {(self.edges[i].doc, self.edges[i].section) for i in edge_idxs}
        ordered = sorted(keys, key=lambda k: (k[0], self.sections[k][0]))
        return [f"{doc}#{section}" for doc, section in ordered]

    def section_text(self, key: str) -> str:
        doc, section = key.split("#", 1)
        return self.sections[(doc, section)][2]

    def edge_line(self, idx: int) -> str:
        edge = self.edges[idx]
        return (
            f"{self.nodes[edge.subject].name} --{edge.predicate}--> "
            f"{self.nodes[edge.object].name}"
        )


def build_graph(relations: dict, docs: list[Document]) -> Graph:
    errors: list[str] = []

    sections: dict[tuple[str, str], tuple[int, int, str]] = {}
    for doc in docs:
        for order, section in enumerate(doc.sections):
            sections[(doc.doc_id, section.title)] = (order, len(sections), section.text)

    nodes: dict[str, Node] = {}
    for raw in relations.get("nodes", []):
        node = Node(
            id=raw["id"],
            type=raw["type"],
            name=raw["name"],
            aliases=list(raw.get("aliases", [])),
        )
        if node.type not in NODE_TYPES:
            errors.append(f"unknown node type {node.type!r} for {node.id}")
        if node.id in nodes:
            errors.append(f"duplicate node id {node.id}")
        nodes[node.id] = node

    edges: list[Edge] = []
    for raw in relations.get("edges", []):
        ev = raw["evidence"]
        edge = Edge(
            subject=raw["subject"],
            predicate=raw["predicate"],
            object=raw["object"],
            doc=ev["doc"],
            section=ev["section"],
            quote=ev["quote"],
        )
        if edge.predicate not in PREDICATES:
            errors.append(f"unknown predicate {edge.predicate!r}")
        for endpoint in (edge.subject, edge.object):
            if endpoint not in nodes:
                errors.append(f"unknown node {endpoint!r} referenced by edge")
        key = (edge.doc, edge.section)
        if key not in sections:
            errors.append(f"unknown evidence section {edge.doc}#{edge.section}")
        elif normalize(edge.quote) not in normalize(sections[key][2]):
            errors.append(
                f"evidence quote not found in {edge.doc}#{edge.section}: {edge.quote!r}"
            )
        edges.append(edge)

    alias_index: list[tuple[str, str]] = []
    seen_aliases: dict[str, str] = {}
    for node in nodes.values():
        for alias in [node.name, *node.aliases]:
            norm = normalize(alias)
            if len(norm) < 2:
                continue
            if norm in seen_aliases and seen_aliases[norm] != node.id:
                errors.append(
                    f"alias {alias!r} maps to both {seen_aliases[norm]} and {node.id}"
                )
            seen_aliases[norm] = node.id
            alias_index.append((norm, node.id))
    alias_index.sort(key=lambda item: (-len(item[0]), item[0]))

    if errors:
        raise GraphError("invalid relations:\n" + "\n".join(errors))

    adjacency: dict[str, list[int]] = {node_id: [] for node_id in nodes}
    for idx, edge in enumerate(edges):
        adjacency.setdefault(edge.subject, []).append(idx)
        adjacency.setdefault(edge.object, []).append(idx)

    return Graph(nodes, edges, adjacency, sections, alias_index)
