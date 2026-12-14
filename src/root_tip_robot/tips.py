"""Root tips from a root mask: per plant, the end of the primary root.

Each connected piece of the mask belongs to the plant whose column holds its top. A plant's
pieces are thinned to a one-pixel skeleton, and the skeleton becomes a graph: neighbouring
pixels are joined (1 px straight, √2 px diagonal), and the ends of different pieces are joined
across gaps of up to max_gap px, where the segmentation broke a root. In each part that is still
connected, the way runs from its top pixel down to the lowest pixel it can reach; the longest
such way is the primary root (a short false piece elsewhere in the column doesn't win), its end
is the tip and its length the length of that way.
"""

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from root_tip_robot.synth import PLANT_X

NEIGHBOURS = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)))


@dataclass
class Tip:
    plant: int  # 0-4, left to right
    tip_px: tuple[int, int] | None  # (row, col), None when the plant has no root
    length_px: float  # primary root length from the top of the plant's root, 0.0 without a root


def _plant_of(col, width):
    return min(range(len(PLANT_X)), key=lambda i: abs(PLANT_X[i] * width - col))


def _skeleton_graph(skeleton, pieces, max_gap):
    """The pixel graph of a skeleton, with the ends of different pieces joined across small gaps."""
    graph = nx.Graph()
    rows, cols = np.nonzero(skeleton)
    graph.add_nodes_from(zip(rows.tolist(), cols.tolist()))
    height, width = skeleton.shape
    for dr, dc, weight in NEIGHBOURS:
        r2, c2 = rows + dr, cols + dc
        inside = (r2 < height) & (c2 >= 0) & (c2 < width)
        linked = inside.copy()
        linked[inside] = skeleton[r2[inside], c2[inside]]
        graph.add_edges_from(((a, b), (c, d), {"weight": weight})
                             for a, b, c, d in zip(rows[linked], cols[linked], r2[linked], c2[linked]))
    ends = [node for node in graph.nodes if graph.degree(node) <= 1]
    for i, a in enumerate(ends):
        for b in ends[i + 1:]:
            gap = math.dist(a, b)
            if pieces[a] != pieces[b] and gap <= max_gap:
                graph.add_edge(a, b, weight=gap)
    return graph


def find_tips(mask: np.ndarray, min_area: int = 20, max_gap: float = 15.0) -> list[Tip]:
    """The root tip of each of the five plants, left to right (min_area and max_gap in px)."""
    labels = label(np.asarray(mask, bool), connectivity=2)
    width = labels.shape[1]
    pieces_of = {plant: [] for plant in range(len(PLANT_X))}
    for region in regionprops(labels):
        if region.area >= min_area:
            top = region.coords[region.coords[:, 0].argmin()]
            pieces_of[_plant_of(top[1], width)].append(region.label)
    tips = []
    for plant, pieces in pieces_of.items():
        if not pieces:
            tips.append(Tip(plant, None, 0.0))
            continue
        skeleton = skeletonize(np.isin(labels, pieces))
        piece_at = {(int(r), int(c)): labels[r, c] for r, c in zip(*np.nonzero(skeleton))}
        graph = _skeleton_graph(skeleton, piece_at, max_gap)
        best = None
        for nodes in nx.connected_components(graph):  # pieces still apart after bridging small gaps
            start = min(nodes)  # the top pixel (the leftmost on a tie)
            distance = nx.single_source_dijkstra_path_length(graph, start)
            tip = max(distance, key=lambda node: (node[0], distance[node]))
            if best is None or distance[tip] > best[1]:
                best = (tip, distance[tip])
        tip, length = best
        tips.append(Tip(plant, (int(tip[0]), int(tip[1])), float(length)))
    return tips
