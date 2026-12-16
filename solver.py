# Розв'язувач задачі з'єднання за 2 цифрами

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import time


@dataclass(frozen=True)
class Edge:
    # Орієнтоване ребро, що представляє один фрагмент пазлу.

    idx: int
    u: str
    v: str
    weight: int
    fragment: str


def load_fragments(path: Path) -> list[str]:
    # Завантажує та перевіряє фрагменти з текстового файлу (мають містити лише цифри).
    fragments: list[str] = []
    for line_num, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        token = raw.strip()
        if not token:
            continue
        if not token.isdigit():
            raise ValueError(f"Line {line_num}: fragment '{token}' must contain only digits.")
        if len(token) < 2:
            raise ValueError(f"Line {line_num}: fragment '{token}' must have at least 2 digits.")
        fragments.append(token)
    if not fragments:
        raise ValueError("Input file contains no fragments.")
    return fragments


def assemble_sequence(fragments: list[str], edge_indices: list[int]) -> str:
    # Збирає фінальний рядок цифр із впорядкованого списку індексів фрагментів.
    if not edge_indices:
        return ""
    parts = [fragments[edge_indices[0]]]
    for ei in edge_indices[1:]:
        parts.append(fragments[ei][2:])
    return "".join(parts)


def verify_chain(fragments: list[str], edge_indices: list[int]) -> str:
    # Перевіряє, що кожен фрагмент використано не більше одного разу та всі стики корректні.
    if len(set(edge_indices)) != len(edge_indices):
        raise ValueError("A fragment was used more than once.")
    for ei in edge_indices:
        if not (0 <= ei < len(fragments)):
            raise ValueError(f"Invalid fragment index: {ei}")
    for a, b in zip(edge_indices, edge_indices[1:]):
        if fragments[a][-2:] != fragments[b][:2]:
            raise ValueError(
                f"Invalid overlap between '{fragments[a]}' and '{fragments[b]}'."
            )
    return assemble_sequence(fragments, edge_indices)


class PuzzleGraph:
    # Орієнтований мультиграф на двоцифрових станах із верхньою оцінкою досяжності.

    def __init__(self, fragments: list[str], reverse: bool = False) -> None:
        self.fragments = fragments
        self.reverse = reverse
        self.edges: list[Edge] = []
        self.out_edges: dict[str, list[int]] = defaultdict(list)
        self.in_edges: dict[str, list[int]] = defaultdict(list)
        nodes_set: set[str] = set()

        for i, frag in enumerate(fragments):
            u, v = (frag[-2:], frag[:2]) if reverse else (frag[:2], frag[-2:])
            edge = Edge(idx=i, u=u, v=v, weight=len(frag) - 2, fragment=frag)
            self.edges.append(edge)
            self.out_edges[u].append(i)
            self.in_edges[v].append(i)
            nodes_set.add(u)
            nodes_set.add(v)

        self.nodes = sorted(nodes_set)
        self.uniform_weight = len({e.weight for e in self.edges}) == 1

    def upper_bound(self, cur: str, used_mask: int) -> int:
        # Обчислює допустиму верхню оцінку залишку довжини шляху з вершини (перевірить).
        vis = {cur}
        queue = [cur]
        in_r: dict[str, int] = defaultdict(int)
        out_r: dict[str, int] = defaultdict(int)
        out_w: dict[str, list[int]] = defaultdict(list)
        in_w: dict[str, list[int]] = defaultdict(list)

        while queue:
            u = queue.pop()
            for ei in self.out_edges[u]:
                if not (used_mask >> ei) & 1:
                    edge = self.edges[ei]
                    out_r[u] += 1
                    in_r[edge.v] += 1
                    if not self.uniform_weight:
                        out_w[u].append(edge.weight)
                        in_w[edge.v].append(edge.weight)
                    if edge.v not in vis:
                        vis.add(edge.v)
                        queue.append(edge.v)

        if self.uniform_weight:
            w = self.edges[0].weight if self.edges else 0
            ub_out = sum(
                min(out_r[u], in_r[u] + (1 if u == cur else 0)) for u in vis
            )
            ub_in = sum(min(in_r[u], out_r[u]) for u in vis) + (
                1 if any(in_r[u] > out_r[u] for u in vis) else 0
            )
            return min(ub_out, ub_in) * w

        ub_out = 0
        ub_in = 0
        extra_in = 0
        for u in vis:
            cap_out = min(out_r[u], in_r[u] + (1 if u == cur else 0))
            if cap_out:
                ub_out += sum(sorted(out_w[u], reverse=True)[:cap_out])
            cap_in = min(in_r[u], out_r[u])
            if cap_in:
                ub_in += sum(sorted(in_w[u], reverse=True)[:cap_in])
            if in_r[u] > out_r[u] and in_w[u]:
                extra_in = max(extra_in, max(in_w[u]))
        return min(ub_out, ub_in + extra_in)

    def beam_search(self, beam_width: int = 500) -> list[int]:
        # Запускає променевий пошук за сумою поточної довжини та верхньої оцінки.
        states: list[tuple[int, int, str, int, tuple[int, ...]]] = []
        for node in self.nodes:
            ub = self.upper_bound(node, 0)
            states.append((ub, 0, node, 0, ()))
        states.sort(reverse=True)
        states = states[:beam_width]

        best_score = 0
        best_path: tuple[int, ...] = ()

        while states:
            nxt: dict[tuple[str, int], tuple[int, int, str, int, tuple[int, ...]]] = {}
            for _, score, cur, mask, path in states:
                for ei in self.out_edges[cur]:
                    if (mask >> ei) & 1:
                        continue
                    edge = self.edges[ei]
                    nmask = mask | (1 << ei)
                    nscore = score + edge.weight
                    npath = path + (ei,)
                    if nscore > best_score:
                        best_score = nscore
                        best_path = npath
                    key = (edge.v, nmask)
                    if key not in nxt:
                        ub = self.upper_bound(edge.v, nmask)
                        nxt[key] = (nscore + ub, nscore, edge.v, nmask, npath)
            if not nxt:
                break
            cand = sorted(nxt.values(), key=lambda x: (x[0], x[1]), reverse=True)
            states = cand[:beam_width]

        return list(best_path)


def _path_score(edges: list[Edge], path: list[int]) -> int:
    return sum(edges[ei].weight for ei in path)


def _improve_lns(graph: PuzzleGraph, path: list[int], max_calls: int = 2500) -> list[int]:
    # Покращує шлях (через вставку циклів, заміну підвідрізків та розширення префікса/суфікса)
    edges = graph.edges

    def find_longer_between(
        u_start: str, u_end: str, base_mask: int, min_score: int
    ) -> list[int] | None:
        best: list[int] | None = None
        best_s = min_score
        calls = 0
        cur_p: list[int] = []

        def dfs(u: str, m: int, s: int) -> None:
            nonlocal best, best_s, calls
            calls += 1
            if calls > max_calls:
                return
            if u == u_end and s > best_s:
                best_s = s
                best = cur_p.copy()
            if s + graph.upper_bound(u, m) <= best_s:
                return
            for ei in graph.out_edges[u]:
                if not (m >> ei) & 1:
                    cur_p.append(ei)
                    dfs(edges[ei].v, m | (1 << ei), s + edges[ei].weight)
                    cur_p.pop()
                    if calls > max_calls:
                        return

        dfs(u_start, base_mask, 0)
        return best

    def extend_prefix(target: str, base_mask: int, max_depth: int) -> list[int]:
        best: list[int] = []
        best_s = 0
        cur_p: list[int] = []

        def dfs_rev(v: str, m: int, s: int) -> None:
            nonlocal best, best_s
            if s > best_s:
                best_s = s
                best = cur_p.copy()
            if len(cur_p) >= max_depth:
                return
            for ei in graph.in_edges[v]:
                if not (m >> ei) & 1:
                    cur_p.append(ei)
                    dfs_rev(edges[ei].u, m | (1 << ei), s + edges[ei].weight)
                    cur_p.pop()

        dfs_rev(target, base_mask, 0)
        return best[::-1]

    def extend_suffix(start: str, base_mask: int, max_depth: int) -> list[int]:
        best: list[int] = []
        best_s = 0
        cur_p: list[int] = []

        def dfs_fwd(u: str, m: int, s: int) -> None:
            nonlocal best, best_s
            if s > best_s:
                best_s = s
                best = cur_p.copy()
            if len(cur_p) >= max_depth:
                return
            for ei in graph.out_edges[u]:
                if not (m >> ei) & 1:
                    cur_p.append(ei)
                    dfs_fwd(edges[ei].v, m | (1 << ei), s + edges[ei].weight)
                    cur_p.pop()

        dfs_fwd(start, base_mask, 0)
        return best

    improved = True
    while improved and path:
        improved = False
        # 1. Вставка циклів (w=0) та заміна середніх підвідрізків (w=1..9)
        for w in range(0, min(10, len(path) + 1)):
            for i in range(len(path) - w + 1):
                u_start = edges[path[i]].u if i < len(path) else edges[path[-1]].v
                u_end = u_start if w == 0 else edges[path[i + w - 1]].v
                base_mask = 0
                for idx, ei in enumerate(path):
                    if idx < i or idx >= i + w:
                        base_mask |= 1 << ei
                min_s = _path_score(edges, path[i : i + w])
                res = find_longer_between(u_start, u_end, base_mask, min_s)
                if res is not None:
                    path = path[:i] + res + path[i + w :]
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # 2. Заміна префікса / суфікса
        for k in range(0, min(7, len(path))):
            m_pref = 0
            for ei in path[k:]:
                m_pref |= 1 << ei
            p_ext = extend_prefix(edges[path[k]].u, m_pref, max_depth=k + 6)
            if _path_score(edges, p_ext) > _path_score(edges, path[:k]):
                path = p_ext + path[k:]
                improved = True
                break

            m_suff = 0
            for ei in path[: len(path) - k]:
                m_suff |= 1 << ei
            s_ext = extend_suffix(edges[path[len(path) - k - 1]].v, m_suff, max_depth=k + 6)
            if _path_score(edges, s_ext) > _path_score(edges, path[len(path) - k :]):
                path = path[: len(path) - k] + s_ext
                improved = True
                break

    return path


def solve_puzzle(fragments: list[str], beam_width: int = 500) -> tuple[list[int], str]:
    # Знаходить найдовший однорядний ланцюжок і повертає (індекси, зібраний рядок).
    if len(fragments) == 1:
        return [0], fragments[0]

    fwd_graph = PuzzleGraph(fragments, reverse=False)
    fwd_path = _improve_lns(fwd_graph, fwd_graph.beam_search(beam_width=beam_width))

    rev_graph = PuzzleGraph(fragments, reverse=True)
    rev_path_raw = _improve_lns(rev_graph, rev_graph.beam_search(beam_width=beam_width))
    rev_path = rev_path_raw[::-1]

    fwd_str = verify_chain(fragments, fwd_path)
    rev_str = verify_chain(fragments, rev_path)

    if len(rev_str) > len(fwd_str):
        return rev_path, rev_str
    return fwd_path, fwd_str


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble the longest single-line digital puzzle (2-digit overlap)."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        default="fragments.txt",
        help="Path to the text file with digit fragments (default: fragments.txt)",
    )
    parser.add_argument(
        "--beam",
        type=int,
        default=500,
        help="Beam width for the search (default: 500)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output file to save the resulting sequence",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    fragments = load_fragments(Path(args.input_file))
    chain, sequence = solve_puzzle(fragments, beam_width=args.beam)
    elapsed = time.perf_counter() - t0

    if args.out is not None:
        args.out.write_text(sequence + "\n", encoding="utf-8")

    print(f"Total fragments in file: {len(fragments)}")
    print(f"Fragments used in chain: {len(chain)}")
    print(f"Resulting sequence length: {len(sequence)} digits")
    print(f"Elapsed time: {elapsed:.3f} s")
    print(f"Sequence:\n{sequence}")


if __name__ == "__main__":
    main()

