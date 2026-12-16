"""Choose navigation links for platforms reached by a verified jump."""

import json
from collections import defaultdict

import numpy as np


def platform_connections(root, jumps, positions, labels, reachable, spacing):
    """Use one straight link per launch portal and reachable receiving surface."""
    transitions = platform_transitions(root, jumps, positions, labels, reachable, spacing)
    return sorted({(source, target) for source, target, _ in transitions})


def platform_transitions(root, jumps, positions, labels, reachable, spacing):
    """Pair each canonical link with the verified launch nodes at its portal."""
    if not jumps:
        return []
    portal_file = root / "surface_portals.json"
    portals = json.loads(portal_file.read_text()) if portal_file.is_file() else []
    by_platform = defaultdict(list)
    for jump in jumps:
        key = (jump["source_component"], jump.get("portal_index"), jump["target_component"])
        by_platform[key].append(jump)

    links = []
    for (source_component, portal_index, target_component), candidates in by_platform.items():
        launch_nodes = sorted({jump["source_node"] for jump in candidates})
        portal = None
        if portal_index is not None and 0 <= portal_index < len(portals):
            portal = portals[portal_index]
        if portal is None:
            # Older maps may have only verified takeoff and landing samples.
            jump = min(candidates, key=lambda item: np.linalg.norm(
                positions[item["target_node"]] - positions[item["source_node"]]
            ))
            links.append((jump["source_node"], jump["target_node"], launch_nodes))
            continue

        center = np.asarray(portal["center"])
        direction = np.asarray(portal["direction"])[[0, 2]]
        direction /= np.linalg.norm(direction)
        source_nodes = np.flatnonzero(reachable & (labels == source_component))
        source = source_nodes[np.linalg.norm(positions[source_nodes] - center, axis=1).argmin()]
        targets = np.flatnonzero(reachable & (labels == target_component))
        delta = positions[targets][:, [0, 2]] - positions[source, [0, 2]]
        forward = delta @ direction
        sideways = abs(delta @ np.array([-direction[1], direction[0]]))

        # Search near the ramp axis, up to the first verified landing front.
        landing_nodes = np.array([jump["target_node"] for jump in candidates])
        landing_delta = positions[landing_nodes][:, [0, 2]] - positions[source, [0, 2]]
        landing_forward = landing_delta @ direction
        ahead = landing_forward > 0
        if ahead.any():
            near = (forward > 0) & (forward <= landing_forward[ahead].min() + spacing)
            aligned = np.flatnonzero(near & (sideways <= spacing))
            if len(aligned):
                best = min(aligned, key=lambda i: (round(float(sideways[i]), 6), forward[i]))
                links.append((int(source), int(targets[best]), launch_nodes))
                continue

        # For offset platforms, keep a verified pair near the portal center.
        jump = min(candidates, key=lambda item: (
            np.linalg.norm(positions[item["source_node"]] - center),
            np.linalg.norm(positions[item["target_node"]] - positions[item["source_node"]]),
        ))
        links.append((jump["source_node"], jump["target_node"], launch_nodes))
    return sorted(links)
